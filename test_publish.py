import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from publish import archive, select, MODES, SETS


class Release(unittest.TestCase):
    def test_selection(self):
        def row(step, rate, n=400):
            return dict(step=step, evaluation="Complete", mean_wer=rate, pack="model.tzf.gz",
                        scores={m: {k: dict(wer=rate, cer=.1, n=n) for k in SETS} for m in MODES})
        state = dict(timed=[row(20, .2), row(40, .01, 12), dict(evaluation="Queued")],
                     midpoints=[row(15, .12)], history=[row(30, .15)])
        self.assertEqual(select(state)["step"], 15)
        self.assertEqual(select(dict(state, fleurs_pending=[15]))["step"], 30)
        self.assertEqual(select(state, 30)["step"], 30)
        with self.assertRaises(ValueError):
            select(state, 40)

    def test_archives(self):
        with TemporaryDirectory() as d, patch("publish.sha", side_effect=lambda path: path.read_bytes()):
            root = Path(d) / "public"
            out = Path(d) / "out"
            out.mkdir()
            for i in (1, 1, 2, 3):
                (out / "README.md").write_text(str(i))
                (out / "SHA256SUMS").write_text(f"{i}  model\n{i}  README.md")
                (out / "model").write_text(str(i))
                self.assertEqual(archive(out, root, str(i)), root / f"v{i}")
            (out / "README.md").write_text("new docs")
            (out / "SHA256SUMS").write_text("3  model\n4  README.md")
            self.assertEqual(archive(out, root, "new"), root / "v3")
            self.assertEqual((root / "v1/model").read_text(), "1")
