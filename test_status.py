"""Exercise timed scoring without the GPU or the production training directory."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import training_status as status


class Checkpoints(unittest.TestCase):
    def test_retention_and_early_stop(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "experiment").mkdir()
            (p / "tokenizer").mkdir()
            step = p / "experiment/checkpoint-500.pt"
            step.write_bytes(b"model")
            os.utime(step, (8100, 8100))
            state = dict(timed_start=1000, history=[], epochs=None, phase="Training epoch 1",
                         eval={"datasets": "benchmarks"}, best_wer=0.1)
            self.assertIsNone(status.queue_checkpoint(p, state, 8199))
            job = status.queue_checkpoint(p, state, 8200)
            step.unlink()
            self.assertEqual((p / "timed/experiment/epoch-500.pt").read_bytes(), b"model")
            scores = {mode: {key: {"wer": .8, "cer": .5, "n": 400}
                             for key, _, _ in status.BENCHMARKS.values()} for mode in status.MODES}
            with patch.object(status, "render", side_effect=status.timed_table), \
                 patch.object(status, "export", return_value=p / "timed/experiment/epoch-500.tzf.gz"), \
                 patch.object(status, "score", return_value=scores) as score:
                status.save(p, state, state["phase"])
                status.update_job(p, job)
                status.run_job(p, job)
                self.assertIn("80.00%", (p / "training_status.html").read_text())
                self.assertEqual(status.load(p)["timed"][0]["mean_wer"], .8)
                status.finish_epoch(p, dict(epoch=.5, step=600))
                self.assertEqual(score.call_count, 1)
                mid = status.load(p)["midpoints"][0]
                self.assertEqual(mid["evaluation"], "Queued")
                status.run_job(p, mid, midpoint=True)
                state = status.load(p)
                self.assertEqual(state["midpoints"][0]["evaluation"], "Complete")
                self.assertNotIn("stop", state)
                self.assertEqual(state["best_wer"], .1)
                state.update(steps=1)
                status.save(p, state, state["phase"])
                status.finish_epoch(p, dict(epoch=1, step=1200))
                self.assertTrue(status.load(p)["stop"])
