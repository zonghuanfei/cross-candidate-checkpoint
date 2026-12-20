"""Reconstruct the tables and paired measurements for Cross."""
import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
from statistics import mean, median
from math import isclose

from main60 import exports, paired, table1
from table2_attribution import analyze as analyze_widths

ROOT = Path(__file__).resolve().parents[1]
MIB = 2**20
PAIR = ("pace", "pacex")


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def select(rows, **filters):
    return [x for x in rows if all(x[key] == val for key, val in filters.items())]


def top1(pred, ref):
    require(len(pred) == len(ref) == 32 and all(len(x) == 8 for x in pred + ref),
            "Expected 32 candidates with eight fixed positions")
    return 100 * sum(a == b for p, r in zip(pred, ref) for a, b in zip(p, r)) / 256


def agreement(rows):
    return mean(top1(r["pred"], r["reference"]) for r in rows)


def avg(rows, field="pause_ms"):
    return mean(x[field] for x in rows)


def correct(x):
    return 100 * mean(v == x["gold"] for v in x["pred"])


def voted(x):
    choices = x["pred"]
    return min(set(choices), key=lambda k: (-choices.count(k), k)) == x["gold"]


def pair(values, n=2):
    return " / ".join(f"{v:.{n}f}" for v in values)


def reduction(a, b):
    return 100 * (1 - b / a)


def summary(rows, token, tag):
    arm = select(rows, pause=token, tag=tag)
    free = select(arm, mode="free")
    fixed = select(arm, mode="fixed8")
    host = avg(arm, "archive_bytes") / MIB
    return dict(n=len(free), n_fixed=len(fixed), host=host,
                total=host + avg(arm, "root_bytes") / MIB, ms=avg(free),
                agreement=agreement(fixed))


def build():
    data = {}
    manifest = load("analysis/records.json")
    for key, spec in manifest.items():
        path = Path("benchmarks") / key / "observations.json"
        obj = load(path)
        data[key] = obj["rows"] if key == "eos" else obj
        require(len(data[key]) == spec["records"], "Unexpected row count in " + key)
    for key in ("main", "dense27", "moe35"):
        banks = {j: load(f"benchmarks/{key}/trajectories/{j}.json") for j in {r["j"] for r in data[key]}}
        for row in data[key]:
            bank, p = banks[row["j"]], row["pause"]
            paths = bank["paths"]
            require(len(paths) == 32 and all(len(seq) >= p for seq in paths),
                    f"Missing candidate tokens in {key} at position {p}")
            if row["mode"] == "fixed8":
                require(bank["reference"][str(p)] == row["reference"], f"Reference mismatch in {key}")
    main = data["main"]
    items = paired(main)
    for name, contents in exports(items).items():
        reference = (ROOT / "results" / name).read_text(encoding="utf-8-sig")
        if name.endswith(".json"):
            require(json.loads(reference) == json.loads(contents), f"Mismatch in {name}")
        else:
            require(reference.splitlines() == contents.splitlines(), f"Mismatch in {name}")
    tables = [[] for _ in range(6)]
    methods = (("pace", "Native 4-bit"), ("row64", "Independent 2-bit"), ("pacex", "Cross"))
    selected = select(main, pause=81, mode="free")
    matched = {}
    for tag, label in methods:
        batch = select(selected, tag=tag)
        matched[tag] = {r["j"]: r for r in batch}
        require(len(batch) == len(matched[tag]) == 60, "One timing per question required")
        scores = [r["answer"] for r in batch]
        numbers = summary(main, 81, tag)
        acc = mean(map(correct, scores))
        top = Decimal(str(numbers["agreement"])).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        tables[1].append([label, f"{numbers['host']:.2f}", f"{numbers['total']:.2f}",
                          f"{numbers['ms']:.2f}", str(top), f"{acc:.2f}", f"{sum(map(voted,scores))}/60"])
    def paired_profile(ids):
        results = {}
        for tag, _ in methods:
            rows = [matched[tag][j] for j in ids]
            answers = [r["answer"] for r in rows]
            results[tag] = dict(n=len(rows), pause_ms=avg(rows), write_ms=avg(rows, "save_ms"),
                                restore_ms=avg(rows, "restore_ms"), accuracy=mean(map(correct,answers)),
                                votes=sum(map(voted, answers)))
            if tag != "pacex":
                delta = [matched[tag][j]["pause_ms"] - matched["pacex"][j]["pause_ms"] for j in ids]
                results[tag].update(shorter_with_cross=sum(d > 0 for d in delta), mean_saving_ms=mean(delta),
                                    min_saving_ms=min(delta), max_saving_ms=max(delta),
                                    reduction_pct=reduction(avg(rows),avg([matched["pacex"][j] for j in ids])))
        return results
    by_dataset = {suite: paired_profile([j for j,r in matched["pace"].items() if r["suite"] == suite])
                  for suite in ("OpenBookQA","CommonsenseQA","LogiQA")}
    by_dataset["All"] = paired_profile(range(60))
    attribution = analyze_widths(data)
    widths = {}
    for width in (16, 32, 128):
        audit = attribution[str(width)]
        ids = [q["question"] for q in audit["by_question"]]
        means = audit["observed"]["mean_of_medians"]
        pause = [means[tag]["pause_ms"] for tag in PAIR]
        e2e = [means[tag]["e2e_ms"] for tag in PAIR]
        widths[width] = dict(pause_ms=pause, e2e_ms=e2e, questions=ids)
        tables[2].append([str(width), pair(pause, 1), f"{reduction(*pause):.2f}%",
                          pair([v / 1000 for v in e2e], 3), f"{reduction(*e2e):.2f}%"])
    # The width experiment times an entire batch write followed by either a single or a full read.
    access = []
    for width in (16, 32, 128):
        runs = data[f"width{width}"]
        ids = sorted({v["j"] for v in runs})
        require(len(ids)==6, "Six paired questions required")
        repetitions = 3 if width == 128 else 5
        for keep in (1, width):
            result = dict(width=width, keep=keep, questions=len(ids), repetitions=repetitions)
            for tag in PAIR:
                groups = [select(runs, j=j, tag=tag, keep=keep) for j in ids]
                require(all(len(group)==repetitions for group in groups), "Width repetitions")
                require(all(isclose(row["pause_ms"],row["save_ms"]+row["restore_ms"]) for group in groups for row in group), "Timing definition")
                result[tag] = {k:mean(median(v[k] for v in group) for group in groups)
                               for k in ("save_ms","restore_ms","pause_ms")}
            result["savings_ms"] = {k: result["pace"][k]-result["pacex"][k] for k in result["pace"]}
            access.append(result)
    detailed = {}
    for key in ("main", "dasc", "codecs", "dense27", "moe35", "hybrid", "live513"):
        records = data[key]
        detailed[key] = {p: {t: summary(records, p, t) for t in sorted({r["tag"] for r in records})}
                         for p in sorted({r["pause"] for r in records})}
    for p in (81, 513):
        for t, name in (("pacex", "Cross"), ("dasc_total", "DASC-NR (total)"),
                        ("dasc_host", "DASC-NR (host)")):
            x = detailed["dasc"][p][t]
            tables[5].append([str(p), name, pair([x["host"], x["total"]]),
                              f"{x['ms']:.2f}", f"{x['agreement']:.2f}%"])
    for t, name in (("pacex", "Cross"), ("dsq2", "DSQ-2"), ("z2r", "ZFP-2")):
        tables[4].append([name] + [pair(detailed["codecs"][p][t][metric] for p in (81, 513))
                                   for metric in ("total", "ms", "agreement")])
    groups = data["grouping"]
    native = {r["j"]: r["pred"] for r in select(groups, tag="native")}
    ablation = {}
    for t, grouping, params in [
            ("row", "Adjacent within a candidate", "Dense, per group"),
            ("dense", "Same prompt, same coordinate", "Dense, per coordinate"),
            ("rank", "Same prompt, same coordinate", "Rank-2 factors"),
            ("mixed", "Mixed prompts, own fork states", "Rank-2 factors"),
            ("noroot", "Same prompt, absolute states", "Rank-2 factors")]:
        arm = select(groups, tag=t)
        bits = 2 + (32 / 32 if t in ("row", "dense") else 2 * 2 * (128 + 128) * 16 / (32 * 128**2))
        ablation[t] = {r["j"]: (100 * r["state_error"], top1(r["pred"], native[r["j"]])) for r in arm}
        errors, agreements = zip(*ablation[t].values())
        tables[0].append([grouping, params, f"{bits:.5f}", f"{mean(errors):.2f}%", f"{mean(agreements):.2f}%"])
    for key, model in (("dense27", "Qwen3.6-27B-FP8"), ("moe35", "Qwen3.6-35B-A3B-FP8")):
        for p, values in detailed[key].items():
            times = [values[t]["ms"] for t in PAIR]
            tables[3].append([model, str(p), pair(times), f"{reduction(*times[:2]):.2f}%",
                              pair(values[t]["agreement"] for t in PAIR)])
    figures = load("figures/data/figure_data.json")
    require(len({r["j"] for r in figures["paired"]}) == len(figures["paired"]) == 60, "Main paired cohort")
    for r in figures["paired"]:
        for tag, _ in methods:
            item = matched[tag][r["j"]]
            require(r["suite"] == item["suite"] and r[tag] == item["pause_ms"], "Main paired observations")
    require(figures["selective_restore"]==access, "Single and full restore")
    lengths = {}
    for frame in figures["latency"]:
        p = frame["tokens"]
        times = []
        for t in ("pace", "pacex", "row64"):
            rows = sorted([x for x in select(main, pause=p, tag=t, mode="free") if x["rank"] < 8],
                          key=lambda r: r["j"])
            require([x["j"] for x in rows] == frame["questions"], "Figure 3 cohort")
            for metric, series in frame["arms"][t].items():
                require([x[metric] for x in rows] == series, f"Figure 3 {p} {t} {metric}")
            times.append(avg(rows))
        require(isclose(reduction(*times[:2]), frame["cut"]), f"Figure 3 {p}")
        lengths[p] = dict(ms=dict(zip(("pace", "pacex", "row64"),times)), reduction=reduction(*times[:2]))
    require(len(figures["ablation"]) == len(native) == 32, "Figure 4 cohort")
    for point in figures["ablation"]:
        for tag in ("dense", "row"):
            error, acc = ablation[tag][point["index"]]
            require(isclose(error, point[tag]["error_pct"]) and isclose(acc, point[tag]["agreement_pct"]),
                    f"Figure 4 {point['index']} {tag}")
    improved = sum(ablation["dense"][j][0] < ablation["row"][j][0] for j in native)
    eos = select(data["eos"], pause=513)
    writeback = {}
    for tag in ("row", "cross"):
        rows = data["writeback"]
        writeback[tag] = dict(error=100 * mean(r["arms"][tag]["after"] for r in rows),
                              agreement=mean(top1(r["arms"][tag]["pred"], r["reference"]) for r in rows))
    forks = {}
    for key in ("fork", "fork_free_dasc"):
        for p in (81, 513):
            for tag in sorted({r["tag"] for r in data[key]}):
                rows = select(data[key], tag=tag, p=p)
                free = select(rows, mode="free")
                forks[f"{key}/{p}/{tag}"] = dict(ms=avg(free, "pause"),
                        host=avg(free, "bytes") / MIB, root=avg(free, "root") / MIB,
                        agreement=agreement(select(rows, mode="fixed8")))
    gains = [ablation["dense"][j][1] - ablation["row"][j][1] for j in native]
    grouping_effect = dict(agreement_gain_pp=mean(gains), improved_agreement=sum(g>0 for g in gains),
                           error_reduction_pct=reduction(*[mean(x[0] for x in ablation[tag].values())
                                                          for tag in ("row", "dense")]))
    # Map the measurements to the table order and terminology in both manuscripts.
    dasc_names = {"Cross": "Cross", "DASC-NR (total)": "DASC · matched total",
                  "DASC-NR (host)": "DASC · matched host"}
    public_dasc = [[p, dasc_names[method], *values] for p, method, *values in tables[5]]
    table2 = []
    for row in tables[2]:
        reference = attribution[row[0]]["counterfactual"]["pause_only"]
        table2.append([*row, f"{reference['reduction_pct']:.2f}%"])
    manuscript = [table1(items), table2, public_dasc, tables[4], tables[0], tables[3]]
    return dict(tables=manuscript, revised_tables=tables, selective_restore=access, main_by_dataset=by_dataset, grouping_effect=grouping_effect, summary=detailed, widths=widths, table2_attribution=attribution, length_subset=lengths,
                improved=improved, eos513=[sum(r[f] for r in eos) for f in ("eos_paths", "candidate_count")],
                writeback=writeback, fork_studies=forks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write the full numerical summary to this JSON file.")
    args = parser.parse_args()
    result = build()
    for key, filename in (("tables", "manuscript_tables"), ("revised_tables", "revised_tables")):
        expected = load(f"analysis/{filename}.json")
        require(len(expected) == len(result[key]) == 6, "Expected six tables")
        for i, (obs, target) in enumerate(zip(result[key], expected), 1):
            require(len(obs) + 1 == len(target), f"{filename}, table {i} row count")
            for j, (row, reference) in enumerate(zip(obs, target[1:]), 1):
                require(row == reference, f"{filename}, table {i}, row {j}\n{row}\n{reference}")
    print("Table 1 at token 81, native PACE-4 / Cross")
    for row in result["tables"][0]:
        print(" | ".join(row))
    print("60 questions, 180 timed rows at token 81, 432 main records across all settings.")
    print("All six manuscript tables and the supplementary summaries agree with the observations.")
    print("Table 2: width | pause (ms) | pause reduction | E2E (s) | observed E2E reduction | pause-only estimate")
    for row in result["tables"][1]:
        print(" | ".join(row))
    print("Inputs for Figures 3 and 4, paired timings and restore measurements agree.")
    if args.out:
        if args.out.resolve().is_relative_to((ROOT / "benchmarks").resolve()):
            parser.error("Choose an output outside the benchmarks directory")
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
