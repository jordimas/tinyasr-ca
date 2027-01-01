"""Recompute streaming WER for the first N FLEURS clips inside the pilot image."""
import argparse
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluate import TinyASR, load_harness, unpack, check_fleurs


def initialize(pack, vad):
    global backend
    backend = TinyASR(Path("/opt/libtinyasr.so"), pack, vad, 1, 4, "ca")
    backend.mode = "streaming"


def decode(record):
    audio, rate = harness.sf.read(manifest.parent / record["audio"], dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    waveform = harness.torch.tensor(audio, dtype=harness.torch.float32)
    if rate != 16000:
        waveform = harness.torchaudio.transforms.Resample(rate, 16000)(waveform.unsqueeze(0)).squeeze(0)
    ref = harness.normalize_text(record["reference"])
    hyp = harness.normalize_text(backend.transcribe(waveform, 16000, "catalan"))
    if not ref:
        raise ValueError("Missing reference")
    return ref, hyp


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("count", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--datasets", type=Path, default=Path("/job/benchmarks"))
    args = parser.parse_args()
    harness = load_harness(Path("/opt/softcatala/asr"))
    harness.torch.set_num_threads(1)
    manifest = args.datasets / "fleurs_ca_test_400/manifest.json"
    data = harness.load_manifest(manifest)
    check_fleurs(data)
    records = data["records"]
    if not 0 < args.count <= len(records):
        parser.error("Invalid count")
    with TemporaryDirectory() as tmp:
        pack = unpack(args.model, Path(tmp))
        vad = unpack(Path("/opt/upstream/models/silero_vad.onnx.gz"), Path(tmp))
        with get_context("fork").Pool(args.workers, initialize, (pack, vad)) as pool:
            refs, hyps = [], []
            for i, (ref, hyp) in enumerate(pool.imap(decode, records[:args.count]), 1):
                refs.append(ref)
                hyps.append(hyp)
                if i % 25 == 0 or i == args.count:
                    print(json.dumps(dict(n=i, wer=harness.wer(refs, hyps))), flush=True)
