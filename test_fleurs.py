import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from eval.apply_fleurs import merge
from eval.evaluate import check_fleurs


class Fleurs(unittest.TestCase):
    def test_recording_names(self):
        rows = [{"audio": f"audio/{name}.wav", "id": 42} for name in (101, 102)]
        check_fleurs({"records": rows})
        with self.assertRaises(ValueError):
            check_fleurs({"records": rows * 2})
        with self.assertRaises(ValueError):
            check_fleurs({"records": [{"audio": "audio/42.wav", "id": 42}]})

    def test_merge_preserves_original_and_openslr(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "100").mkdir()
            mode = "full-context"
            filename = f"tinyasr-ca-{mode}.json"
            score = dict(wer=.2, cer=.1, n=12)
            old = dict(model=Path(filename).stem, evaluated_at="old",
                       benchmarks=dict(fleurs_ca=score, openslr69_ca=score))
            path = root / filename
            path.write_text(json.dumps(old))
            self.assertIsNone(merge(root, "100", root, 12))
            for n in (11, 12):
                new = dict(old, evaluated_at="new", benchmarks=dict(fleurs_ca=dict(score, n=n, wer=.3)))
                (root / "100" / filename).write_text(json.dumps(new))
                if n == 11:
                    with self.assertRaises(ValueError):
                        merge(root, "100", root, 12, modes=(mode,))
                    self.assertEqual(json.loads(path.read_text()), old)
            for _ in range(2):
                rows = merge(root, "100", root, 12, modes=(mode,))[mode]
                self.assertEqual(rows["openslr69_ca"], score)
                self.assertEqual(rows["fleurs_ca"]["wer"], .3)
                self.assertEqual(json.loads((root / "previous/100" / filename).read_text()), old)
