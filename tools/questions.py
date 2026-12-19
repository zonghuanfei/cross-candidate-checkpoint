"""Recover the 60 question texts and choices at the dataset revisions used in the paper."""
import argparse
import io
import json
from pathlib import Path
import random
import re

ROOT = Path(__file__).resolve().parents[1]
SEEDS = {"OpenBookQA": 42011, "CommonsenseQA": 42012, "LogiQA": 42013}


def download(url):
    import requests
    response = requests.get(url, timeout=90)
    response.raise_for_status()
    return response.content


def parse_rows(suite, data):
    if suite == "LogiQA":
        blocks = re.split(r"\n\s*\n", data.decode("utf-8-sig").strip().replace("\r", ""))
        for index, block in enumerate(blocks):
            lines = [s.strip() for s in block.splitlines() if s.strip()]
            if len(lines) < 7 or lines[0].lower() not in list("abcd"):
                raise ValueError(f"Malformed LogiQA item {index}")
            options = [re.sub(r"^[A-Da-d][.、)]\s*", "", s).strip() for s in lines[-4:]]
            yield dict(id=str(index), text="\n".join(lines[1:-4]), options=options,
                       answer="abcd".index(lines[0].lower()))
    else:
        import pyarrow.parquet as pq
        for row in pq.read_table(io.BytesIO(data)).to_pylist():
            options = row["choices"]
            yield dict(id=str(row["id"]), text=row.get("question_stem", row.get("question")),
                       options=options["text"], answer=options["label"].index(row["answerKey"]))


def check_selection(items):
    observations = json.loads((ROOT / "benchmarks/main/observations.json").read_text(encoding="utf-8-sig"))
    if len(items) != 60:
        raise ValueError("Expected 60 main questions")
    for row in observations:
        j = row["j"]
        item = items[j]
        if (item["id"], item["suite"], item["index"], item["rank"]) != (row["id"], row["suite"], j, row["rank"]):
            raise ValueError(f"Question order differs at {j}")
        if row["mode"] == "free" and item["answer"] != row["answer"]["gold"]:
            raise ValueError(f"Answer key differs at {j}")
        if row["pause"] not in item["lengths"] or not item["text"].strip():
            raise ValueError(f"Invalid prompt or pause list for item {j}")


def fetch_breadth():
    sources = json.loads((ROOT / "experiments/breadth_sources.json").read_text(encoding="utf-8-sig"))
    output = []
    for offset, spec in enumerate(sources):
        suite = spec["suite"]
        pool = list(parse_rows(suite, download(spec["url"])))
        if len(pool) != spec["source_rows"] or len({x["id"] for x in pool}) != len(pool):
            raise ValueError(f"Unexpected input rows in {suite}")
        for rank, item in enumerate(random.Random(SEEDS[suite]).sample(pool, 20)):
            item.update(suite=suite, rank=rank, lengths=[81, 257, 513] if rank < 8 else [81],
                        index=rank * 3 + offset)
            output.append(item)
    output.sort(key=lambda x: x["index"])
    check_selection(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("breadth_questions.json"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose an unused output filename")
    items = fetch_breadth()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"Recovered {len(items)} questions, options and answer keys in {args.out}")


if __name__ == "__main__":
    main()
