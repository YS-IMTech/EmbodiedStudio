"""Batch records should agree with the individual task files after interruption."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from embodied_studio.evaluation import benchmark_evaluation as batch


class InterruptedBatchTest(unittest.TestCase):
    def test_interrupt_first_task(self):
        self.check_interruption([], ["interrupted"])

    def test_interrupt_after_success_and_failure(self):
        success = [{"status": "completed", "result": {"score": 0}}]
        self.check_interruption(
            [success, RuntimeError("simulator failed")],
            ["completed", "failed", "interrupted"],
        )

    def check_interruption(self, prior, statuses):
        with TemporaryDirectory() as root:
            config = batch.EvaluationConfig(results_root=root)
            entries = [{"id": name} for name in ("R01", "D01", "R02", "D02")]
            interrupt = KeyboardInterrupt()
            configs = [iter([(entry, config)]) for entry in entries]
            outcomes = [*prior, interrupt]
            with (
                patch.object(batch, "select_benchmarks", return_value=entries),
                patch.object(batch, "benchmark_configs", side_effect=configs),
                patch.object(batch, "run_evaluation", side_effect=outcomes) as run,
                self.assertRaises(KeyboardInterrupt) as caught,
            ):
                batch.evaluate_benchmarks(config)

            self.assertIs(caught.exception, interrupt)
            self.assertEqual(run.call_count, len(statuses))
            (directory,) = (Path(root) / "batches").iterdir()
            self.assertTrue((directory / "batch.json").is_file())
            report = json.loads((directory / "batch.json").read_text())
            self.assertEqual(report["status"], "interrupted")
            self.assertEqual(report["task_count"], len(entries))
            self.assertEqual(report["completed"], statuses.count("completed"))
            self.assertEqual(report["failed"], statuses.count("failed"))
            self.assertEqual([task["status"] for task in report["tasks"]], statuses)
            for index, task in enumerate(report["tasks"]):
                path = directory / (entries[index]["id"] + ".json")
                self.assertEqual(task, json.loads(path.read_text()))
            self.assertIsNone(report["tasks"][-1]["score"])
