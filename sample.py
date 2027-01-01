# /// script
# requires-python = ">=3.12"
# dependencies = ["tinyasr==0.3.0", "huggingface_hub"]
# ///
"""Run with uv run sample.py recording.wav."""
import gzip
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download
from tinyasr import Model

if len(sys.argv) != 2:
    raise SystemExit("Usage: uv run sample.py recording.wav")

pack = hf_hub_download("softcatala/tinyasr-ca", "models/ca.tzf.gz")
vad_gz = hf_hub_download("TelegramMessenger/TinyASR", "models/silero_vad.onnx.gz")
with TemporaryDirectory() as tmp:
    vad = Path(tmp) / "vad.onnx"
    vad.write_bytes(gzip.decompress(Path(vad_gz).read_bytes()))
    model = Model(pack, vad=str(vad), offline=True)
    print(model.transcribe(sys.argv[1], language="ca").text)
