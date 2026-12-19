"""Prepare a fresh working directory for a Linux GPU experiment. No model is loaded."""
import argparse
import io
import json
from pathlib import Path
import random
import shutil

from questions import check_selection, download, fetch_breadth

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fetch_inputs():
    import pyarrow.parquet as pq
    breadth = fetch_breadth()
    pinned = read(EXPERIMENTS / "mc_source.json")

    def get_split(name):
        data = download(pinned[name]["url"])
        return pq.read_table(io.BytesIO(data)).to_pylist()

    mm, arc = get_split("mmlu"), get_split("arc")
    rng=random.Random(40211)
    rows=[]
    for subject in ['math','business','economics','history','psychology','philosophy','law','physics']:
        pool=[a for a in mm if a['category']==subject and len(a['options'])<=10]
        for a in rng.sample(pool,32):
            rows.append(dict(suite='MMLU-Pro',group=subject,id=str(a['question_id']),text=a['question'],options=a['options'],answer=int(a['answer_index'])))
    for x in rng.sample([a for a in arc if a['answerKey'] in a['choices']['label'] and len(a['choices']['text'])<=10],256):
        rows.append(dict(suite='ARC-Challenge',group='all',id=x['id'],text=x['question'],options=x['choices']['text'],answer=x['choices']['label'].index(x['answerKey'])))
    rng.shuffle(rows)
    assert len({(r['suite'],r['id']) for r in rows})==512

    return breadth, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--bank", choices=["main", "dense27", "moe35"], default="main")
    parser.add_argument("--study", choices=["main", "dasc", "width", "ablation", "codecs", "fork", "writeback"],
                        default="main", help="Add the corresponding study scripts for the main model.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--inputs", type=Path, help="Folder containing breadth_questions.json and held_questions.json")
    source.add_argument("--fetch", action="store_true", help="Download and sample the five pinned public splits")
    a = parser.parse_args()
    if a.destination.exists():
        parser.error("Choose a new destination")
    if a.study != "main" and a.bank != "main":
        parser.error("Additional studies use the main model")
    if a.fetch:
        breadth, held = fetch_inputs()
    else:
        breadth = read(a.inputs / "breadth_questions.json")
        held = read(a.inputs / "held_questions.json")
    if len(breadth) != 60 or len(held) != 512:
        raise ValueError("Expected 60 evaluation questions and 512 supporting items")
    check_selection(breadth)
    out = a.destination.resolve()
    shutil.copytree(EXPERIMENTS / ("q35" if a.bank == "moe35" else "q27"), out)
    shutil.copytree(ROOT / "third_party/StateQuant", out / "sq_source")
    shutil.copytree(ROOT / "benchmarks" / a.bank / "trajectories", out / "breadth_banks")
    (out / "inputs").mkdir()
    for path, obj in [(out / "breadth_questions.json", breadth), (out / "inputs/held_questions.json", held)]:
        path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    if a.study != "main":
        extra = EXPERIMENTS / "studies"
        for path in extra.glob("*"):
            if path.is_file() and path.suffix in {".py", ".c", ".json"}:
                shutil.copy2(path, out / path.name)
        if a.study == "dasc":
            # Route both head masks through the same PACE-4 decoder.
            driver = out / "pc_independent_trial.py"
            s = driver.read_text(encoding="utf-8")
            pattern = "('pacex','row64','rowres')"
            if pattern not in s:
                raise ValueError("Unexpected PACE driver")
            driver.write_text(s.replace(pattern, "('pacex','row64','rowres','dasc_total','dasc_host')"),
                              encoding="utf-8")
    print(f"Prepared {a.bank}/{a.study} with {len(breadth)} evaluation questions and {len(held)} source items.")


if __name__ == "__main__":
    main()
