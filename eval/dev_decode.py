"""Paired full-context decoding on every Common Voice development cut."""
import argparse
import gzip
import json
from multiprocessing import get_context
from pathlib import Path
import random
import tempfile
import time

from evaluate import TinyASR, load_harness, unpack


def setup(paths, vad):
    global models
    models = {name: TinyASR(Path("/opt/libtinyasr.so"), pack, vad, 1, beam)
              for name, (pack, beam) in paths.items()}


def decode(cut):
    path = cut["recording"]["sources"][0]["source"]
    audio, sr = harness.sf.read(path, dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    wav = harness.torch.tensor(audio, dtype=harness.torch.float32)
    if sr != 16000:
        wav = harness.torchaudio.transforms.Resample(sr, 16000)(wav.unsqueeze(0)).squeeze(0)
    raw = cut["supervisions"][0]["text"]
    result = dict(id=cut["id"], duration=cut["duration"], text=raw,
                  ref=harness.normalize_text(raw), models={})
    names = list(models)
    random.Random(cut["id"]).shuffle(names)
    for name in names:
        start = time.perf_counter()
        hypothesis = models[name].transcribe(wav, 16000, "catalan")
        elapsed = time.perf_counter() - start
        result["models"][name] = dict(text=hypothesis, hyp=harness.normalize_text(hypothesis),
                                      seconds=elapsed)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("steps", nargs=2, type=int)
    parser.add_argument("--final-epoch", type=int, help="Use this full epoch for the second step")
    parser.add_argument("--workers", default=3, type=int)
    args = parser.parse_args()
    harness = load_harness(Path("/opt/softcatala/asr"))
    harness.torch.set_num_threads(1)
    with gzip.open(args.run / "dev.cuts.jsonl.gz", "rt") as source:
        cuts = [json.loads(line) for line in source]
    assert len(cuts) == len({cut["id"] for cut in cuts}) == 500
    assert all(cut["id"].startswith("cv_dev-") and cut["start"] == 0 for cut in cuts)
    directory = args.run / "analysis"
    directory.mkdir(exist_ok=True)
    output = directory / ("dev-" + "-".join(map(str, args.steps)) + ".jsonl")
    with tempfile.TemporaryDirectory() as tmp:
        vad = unpack(Path("/opt/upstream/models/silero_vad.onnx.gz"), Path(tmp))
        paths = {}
        for step in args.steps:
            path = args.run / f"timed/experiment/epoch-{step}.tzf.gz"
            if args.final_epoch and step == args.steps[1]:
                state = json.loads((args.run / "training_status.json").read_text())
                row = next(row for row in state["history"] if row["epoch"] == args.final_epoch)
                if row["step"] != step:
                    raise ValueError("Epoch and requested step do not match")
                path = args.run / row["pack"]
            pack = unpack(path, Path(tmp))
            paths[f"{step}-b4"] = pack, 4
        paths[f"{step}-b8"] = pack, 8
        with get_context("fork").Pool(args.workers, setup, (paths, vad)) as pool, \
                output.with_suffix(".partial").open("w") as out:
            for n, row in enumerate(pool.imap(decode, cuts), 1):
                print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
                if n % 50 == 0:
                    print(n, flush=True)
        output.with_suffix(".partial").replace(output)
