"""Pair the 60 main questions across the three checkpoint formats at token 81."""
import argparse
import csv
import io
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
SETS = ("OpenBookQA", "CommonsenseQA", "LogiQA")
METHODS = ("pace", "row64", "pacex")
LABELS = {"pace": "native", "row64": "independent", "pacex": "cross"}
OBS = ROOT / "benchmarks/main/observations.json"


def fail_if(condition, message):
    if condition:
        raise ValueError(message)


def load_rows():
    return json.loads(OBS.read_text(encoding="utf-8-sig"))


def validate(rows):
    """Each key describes one measurement, not an additional question."""
    measurements = {}
    identities = {}
    for r in rows:
        j = r["j"]
        key = (j, r["pause"], r["mode"], r["tag"])
        fail_if(key in measurements, f"Repeated measurement {key}")
        measurements[key] = r
        ident = (r["suite"], r["id"])
        fail_if(identities.setdefault(j, ident) != ident, f"Inconsistent source ID for {j}")
        fail_if(r["suite"] != SETS[j % 3] or r["rank"] != j // 3, f"Invalid order for {j}")
        if r["mode"] == "free":
            values = r["save_ms"], r["restore_ms"], r["pause_ms"]
            fail_if(not all(math.isfinite(v) and v >= 0 for v in values)
                    or not math.isclose(values[0] + values[1], values[2]), f"Timing mismatch {key}")
            predictions = r["answer"]["pred"]
            nchoices = 5 if r["suite"] == "CommonsenseQA" else 4
            fail_if(len(predictions) != 32 or any(a not in range(nchoices)
                    for a in predictions + [r["answer"]["gold"]]), f"Answer mismatch {key}")
        elif r["mode"] == "fixed8":
            for name in ("pred", "reference"):
                fail_if(len(r[name]) != 32 or any(len(v) != 8 for v in r[name]),
                        f"Expected 32 by 8 tokens in {name} for {key}")
    expected = {(j, p, m, tag)
                for p, m, n in ((81, "free", 60), (257, "free", 24), (513, "free", 24),
                                (81, "fixed8", 12), (257, "fixed8", 12), (513, "fixed8", 12))
                for j in range(n) for tag in METHODS}
    fail_if(len(set(identities.values())) != 60, "Expected 60 distinct dataset and question ID pairs")
    fail_if(measurements.keys() != expected,
            f"Unexpected coverage. Missing {sorted(expected - measurements.keys())[:2]}, "
            f"extra {sorted(measurements.keys() - expected)[:2]}")
    for j in range(60):
        gold = {r["answer"]["gold"] for r in rows if r["j"] == j and r["mode"] == "free"}
        fail_if(len(gold) != 1, f"Inconsistent answer key for {j}")
    return measurements


def letter(i):
    return chr(65 + i)


def paired(rows):
    measurements = validate(rows)
    output = []
    for j in range(60):
        native = measurements[j, 81, "free", "pace"]
        truth = native["answer"]["gold"]
        item = dict(index=j, dataset=native["suite"], question_id=native["id"],
                    gold=letter(truth), fixed8=j < 12, long_pauses=j < 24)
        for tag in METHODS:
            r = measurements[j, 81, "free", tag]
            preds = r["answer"]["pred"]
            counts = Counter(preds)
            vote = min(counts, key=lambda a: (-counts[a], a))
            item[LABELS[tag]] = dict(write_ms=r["save_ms"], readback_ms=r["restore_ms"],
                                     pause_ms=r["pause_ms"], correct_candidates=counts[truth],
                                     vote=letter(vote), answers="".join(map(letter, preds)))
        output.append(item)
    return output


def exports(items):
    # Keep the CSV short enough to read in a browser. JSON retains all candidate answers.
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["index", "dataset", "question_id", "gold", "native_ms", "independent_ms",
                     "cross_ms", "native_vote", "independent_vote", "cross_vote", "fixed8", "long_pauses"])
    for r in items:
        writer.writerow([r[k] for k in ("index", "dataset", "question_id", "gold")]
                        + [format(r[k]["pause_ms"], ".6f") for k in LABELS.values()]
                        + [r[k]["vote"] for k in LABELS.values()]
                        + [int(r["fixed8"]), int(r["long_pauses"])])
    return {"paired_60.csv": buf.getvalue(),
            "paired_60.json": json.dumps(items, indent=2, ensure_ascii=False) + "\n"}


def table1(items):
    result = []
    for suite in (*SETS, "All datasets"):
        part = [r for r in items if suite == "All datasets" or r["dataset"] == suite]
        def stats(k):
            times = mean(r[k]["pause_ms"] for r in part)
            accuracy = 100 * sum(r[k]["correct_candidates"] for r in part) / (32 * len(part))
            votes = sum(r[k]["vote"] == r["gold"] for r in part)
            return f"{times:.2f}", f"{accuracy:.2f}", str(votes)
        result.append([suite, str(len(part))] +
                      [f"{a} / {b}" for a, b in zip(stats("native"), stats("cross"))])
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, help="Write paired_60.csv and paired_60.json in a new directory")
    args = ap.parse_args()
    items = paired(load_rows())
    print("32 candidates per question, paused at token 81. Pairs show native PACE-4 / Cross.")
    print("Dataset              n     Pause (ms)       Candidate accuracy (%)     Correct by vote")
    for name, n, ms, acc, votes in table1(items):
        print(f"{name:<20} {n:>2}    {ms:<18} {acc:<26} {votes}")
    print("24 of these questions also have longer pauses. 12 have fixed-history comparisons.")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        for name, value in exports(items).items():
            (args.out / name).write_text(value, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
