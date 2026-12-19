"""Checks for the question set and the published paired measurements."""
import json
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import main60


class MainExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = main60.load_rows()
        cls.items = main60.paired(cls.rows)

    def test_questions_and_subsets(self):
        for name in main60.SETS:
            block = [q for q in self.items if q["dataset"] == name]
            self.assertEqual(len({q["question_id"] for q in block}), 20)
            self.assertEqual(sum(q["long_pauses"] for q in block), 8)
            self.assertEqual(sum(q["fixed8"] for q in block), 4)
        self.assertEqual([q["index"] for q in self.items], list(range(60)))

    def test_export_and_table(self):
        for name, expected in main60.exports(self.items).items():
            saved = (ROOT / "results" / name).read_text(encoding="utf-8")
            self.assertEqual(saved, expected)
        report = json.loads((ROOT / "analysis/manuscript_tables.json").read_text(encoding="utf-8"))
        self.assertEqual(main60.table1(self.items), report[0][1:])

    def test_missing_and_duplicate_measurements(self):
        with self.assertRaises(ValueError):
            main60.paired(self.rows[:-1])
        with self.assertRaises(ValueError):
            main60.paired(self.rows + self.rows[:1])

    def test_inconsistent_answers(self):
        rows = deepcopy(self.rows)
        row = next(r for r in rows if r["mode"] == "free")
        row["answer"]["gold"] = (row["answer"]["gold"] + 1) % 4
        with self.assertRaises(ValueError):
            main60.paired(rows)


if __name__ == "__main__":
    unittest.main()
