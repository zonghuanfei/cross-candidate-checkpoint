"""Rebuild Table 2 and two counterfactual timing contrasts using the standard library."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
REPEATS = {16: 5, 32: 5, 128: 3}
QUESTIONS = (1, 5, 9, 13, 17, 25)
TAGS = ("pace", "pacex")
FIELDS = ("gen_ms", "pause_ms", "e2e_ms")


def load_width(width):
    path = ROOT / "benchmarks" / f"width{width}" / "observations.json"
    return json.loads(path.read_text(encoding="utf-8-sig"))


def full_batch_groups(records, width):
    """Require a complete, paired design. Exclude all single-candidate readbacks."""
    groups = {(q, tag): {} for q in QUESTIONS for tag in TAGS}
    expected = set(range(REPEATS[width]))
    for row in records:
        if row["b"] != width or row["keep"] not in (1, width):
            raise ValueError(f"Unexpected width or restore count at width {width}")
        if row["keep"] == 1:
            continue
        key = row["j"], row["tag"]
        rep = row["rep"]
        if key not in groups or rep not in expected or rep in groups[key]:
            raise ValueError(f"Invalid or duplicate full-batch trial: {width}, {key}, {rep}")
        if not all(math.isfinite(row[k]) and row[k] >= 0
                   for k in (*FIELDS, "save_ms", "restore_ms")):
            raise ValueError(f"Invalid timing: {width}, {key}, {rep}")
        if not math.isclose(row["pause_ms"], row["save_ms"] + row["restore_ms"],
                            rel_tol=1e-9, abs_tol=1e-6):
            raise ValueError(f"Invalid pause components: {width}, {key}, {rep}")
        if row["e2e_ms"] < row["gen_ms"] + row["pause_ms"] - 1e-6:
            raise ValueError(f"Inconsistent timing boundaries: {width}, {key}, {rep}")
        groups[key][rep] = row
    for key, group in groups.items():
        if set(group) != expected:
            raise ValueError(f"Missing full-batch trial: {width}, {key}")
    return groups


def summarize_question(question, groups):
    # Each metric has its own median. Retain the paper's order of operations.
    medians = {}
    for tag in TAGS:
        records = groups[question, tag].values()
        medians[tag] = {field: median(row[field] for row in records) for field in FIELDS}
    p, c = (medians[t] for t in TAGS)
    gap = {field: p[field] - c[field] for field in FIELDS}
    # Generation-only sensitivity: keep all other terms of the Cross total.
    equal_gen = c["e2e_ms"] - c["gen_ms"] + p["gen_ms"]
    # Primary reference: replace only PACE's pause term with the Cross pause.
    common_nonpause = p["e2e_ms"] - p["pause_ms"]
    pause_only = common_nonpause + c["pause_ms"]
    return {
        "question": question,
        "measured_medians": medians,
        "pace_minus_cross": gap,
        "summary_remainder_ms": gap["e2e_ms"] - gap["gen_ms"] - gap["pause_ms"],
        "modeled": {
            "common_pace_gen_ms": p["gen_ms"],
            "cross_e2e_equal_gen_ms": equal_gen,
            "common_pace_nonpause_ms": common_nonpause,
            "cross_e2e_pause_only_ms": pause_only,
        },
    }


def analyze_width(records, width):
    groups = full_batch_groups(records, width)
    questions = [summarize_question(q, groups) for q in QUESTIONS]
    means = {
        tag: {k: mean(q["measured_medians"][tag][k] for q in questions) for k in FIELDS}
        for tag in TAGS
    }
    e0 = means["pace"]["e2e_ms"]
    p0 = means["pace"]["pause_ms"]
    gap = {k: mean(q["pace_minus_cross"][k] for q in questions) for k in FIELDS}
    modeled = {}
    for key in ("equal_gen", "pause_only"):
        cross_time = mean(q["modeled"][f"cross_e2e_{key}_ms"] for q in questions)
        modeled[key] = {
            "pace_e2e_ms": e0,
            "cross_e2e_ms": cross_time,
            "saving_ms": e0 - cross_time,
            "reduction_pct": 100 * (e0 - cross_time) / e0,
        }
    if not math.isclose(modeled["pause_only"]["saving_ms"], gap["pause_ms"], abs_tol=1e-9):
        raise ArithmeticError("Pause-only contrast failed")
    return {
        "width": width,
        "repetitions_per_question_and_method": REPEATS[width],
        "full_batch_records": 2 * len(QUESTIONS) * REPEATS[width],
        "observed": {
            "mean_of_medians": means,
            "pace_minus_cross": gap,
            "pause_reduction_pct": 100 * gap["pause_ms"] / p0,
            "e2e_reduction_pct": 100 * gap["e2e_ms"] / e0,
            "summary_remainder_ms": mean(q["summary_remainder_ms"] for q in questions),
            "question_ranges_ms": {
                k: [min(q["pace_minus_cross"][k] for q in questions),
                    max(q["pace_minus_cross"][k] for q in questions)] for k in FIELDS
            },
        },
        "counterfactual": modeled,
        "by_question": questions,
    }


def analyze(data=None):
    return {str(w): analyze_width(load_width(w) if data is None else data[f"width{w}"], w)
            for w in REPEATS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write the full per-question JSON audit.")
    args = parser.parse_args()
    results = analyze()
    print("Full batch at token 81. Differences are PACE minus Cross in milliseconds.")
    print("Width  Observed E2E  Gen gap  Pause gap  E2E gap  Remainder  Equal-gen*  Pause-only*")
    for width, item in results.items():
        obs = item["observed"]
        gap = obs["pace_minus_cross"]
        sim = item["counterfactual"]
        print(f"{width:>5} {obs['e2e_reduction_pct']:>12.2f}% {gap['gen_ms']:>8.2f} "
              f"{gap['pause_ms']:>10.2f} {gap['e2e_ms']:>8.2f} {obs['summary_remainder_ms']:>10.2f} "
              f"{sim['equal_gen']['reduction_pct']:>9.2f}% {sim['pause_only']['reduction_pct']:>11.2f}%")
    print("* Modeled contrasts after within-question medians, relative to measured PACE E2E.")
    if args.out:
        # Avoid writing results over any input records, even via a path alias.
        target = args.out.resolve()
        if target.is_relative_to((ROOT / "benchmarks").resolve()):
            parser.error("Choose an output outside the benchmarks directory")
        target.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
