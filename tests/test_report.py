"""Exercise evaluation reports without the simulator, model weights or GPUs."""

import json
import tempfile
import unittest
from pathlib import Path

from evaluation.report import build_report, summarize_seeds


class EvaluationReportTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.prefix = Path(temp.name) / "seen_600000"

    def log(self, seed, counts, suite="libero_dig_seen"):
        directory = Path(f"{self.prefix}_{seed}")
        directory.mkdir()
        plan = [[suite, task] for task in range(len(counts))]
        for task, (successes, total) in enumerate(counts):
            row = dict(suite=suite, task_id=task, successes=successes, total=total)
            header = f"EVAL_PLAN: {json.dumps(plan)}\n" if task == 0 else ""
            (directory / f"eval_rank{task}.txt").write_text(
                header + f"GLOBAL_RESULT_LOG: {json.dumps(row)}\n", encoding="utf-8"
            )
        return directory

    def test_multiple_ranks_and_seeds(self):
        directory = self.log(7, [(2, 2), (1, 2)])
        self.log(42, [(1, 2), (0, 2)])
        report, total = build_report(directory, 7, 2)
        self.assertEqual(total, 4)
        self.assertIn("Success rate: 75.00%", report)
        text = summarize_seeds(self.prefix, [7, 42], 2)
        self.assertIn("Mean success rate: 50.00%", text)
        self.assertIn("Sample standard deviation: 35.36 pp", text)

    def test_do_not_average_incompatible_or_partial_runs(self):
        self.log(7, [(2, 2)])
        self.log(42, [(1, 1)])
        self.log(123, [(2, 2)], suite="libero_dig_unseen")
        self.log(234, [(2, 2)])
        for seed in (42, 123, 234, 345):
            with self.subTest(seed=seed):
                summary = summarize_seeds(self.prefix, [7, seed], 2, failed=[234] if seed == 234 else [])
                self.assertIn("INCOMPLETE", summary)
                self.assertNotIn("Mean success rate", summary)
        with self.assertRaises(ValueError):
            summarize_seeds(self.prefix, [7, 7], 2)

    def test_duplicate_result_and_failed_worker(self):
        directory = self.log(7, [(2, 2)])
        report, _ = build_report(directory, 7, 2, worker_failed=True)
        self.assertIn("Success rate: unavailable", report)
        line = (directory / "eval_rank0.txt").read_text().splitlines()[-1]
        (directory / "eval_rank1.txt").write_text(line + "\n", encoding="utf-8")
        report, _ = build_report(directory, 7, 2)
        self.assertIn("duplicate result", report)
        self.assertIn("Success rate: unavailable", report)


if __name__ == "__main__":
    unittest.main()
