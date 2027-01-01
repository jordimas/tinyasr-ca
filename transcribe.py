"""Transcribe one Catalan audio file on CPU using the local TinyASR pilot image."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile


def transcribe(audio, pack):
    import soundfile as sf
    import torch
    from eval.evaluate import TinyASR, unpack

    samples, rate = sf.read(audio, dtype="float32", always_2d=True)
    waveform = torch.from_numpy(samples.mean(axis=1))
    if rate != 16000:
        from torchaudio.functional import resample
        waveform = resample(waveform, rate, 16000)
    with tempfile.TemporaryDirectory() as tmp:
        model = TinyASR(Path("/opt/libtinyasr.so"), unpack(pack, Path(tmp)),
                        unpack(Path("/opt/upstream/models/silero_vad.onnx.gz"), Path(tmp)),
                        threads=1, beam=4, language="ca")
        try:
            return model.transcribe(waveform, 16000, "ca")
        finally:
            model.close()


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    work = Path(os.getenv("PILOT_WORK", f"/tmp/tinyasr-ca-{os.getuid()}"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, nargs="?")
    parser.add_argument("--pack", type=Path, default=root / "public/v1/models/ca.tzf.gz")
    args = parser.parse_args()
    if args.audio is None:
        dataset = work / "benchmarks/fleurs_ca_test_400"
        if not (dataset / "manifest.json").is_file():
            parser.error("Pass an audio file or prepare the FLEURS dataset first")
        records = json.loads((dataset / "manifest.json").read_text())["records"]
        args.audio = dataset / next(r["audio"] for r in records if str(r["id"]) == "1941")
    for path in (args.audio, args.pack):
        if not path.is_file():
            parser.error(f"Missing {path}. Supply an audio file and a local model pack.")
    if Path("/opt/libtinyasr.so").exists():
        print(transcribe(args.audio, args.pack))
    else:
        subprocess.run(["docker", "run", "--rm", "--network", "none",
                        "--user", f"{os.getuid()}:{os.getgid()}",
                        "-v", f"{root}/transcribe.py:/src/transcribe.py:ro",
                        "-v", f"{root}/eval:/src/eval:ro",
                        "-v", f"{args.audio.resolve()}:/input:ro",
                        "-v", f"{args.pack.resolve()}:/ca.tzf.gz:ro",
                        "tinyasr-ca:pilot", "python", "/src/transcribe.py",
                        "/input", "--pack", "/ca.tzf.gz"], check=True)
