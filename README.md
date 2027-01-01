# TinyASR Catalan

> **Avís:** Aquest projecte està en curs. Aquest és el millor model que tenim fins ara. Continuem treballant-hi.

[Softcatalà’s Catalan speech recognizer](https://huggingface.co/softcatala/tinyasr-ca) supports streaming and full-context transcription on CPU. The INT4 pack is about 29 MB.

## Transcribe audio

Run `uv run sample.py recording.wav`. [uv](https://docs.astral.sh/uv/) installs dependencies for [sample.py](sample.py) automatically.

### Python 3.12+

Requires [`tinyasr==0.3.0`](https://github.com/yshalsager/tinyasr-python) for transcription and `huggingface_hub` for model downloads. Audio stays local.

```bash
python -m pip install tinyasr==0.3.0 huggingface_hub
```

```python
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download
from tinyasr import Model

pack = hf_hub_download("softcatala/tinyasr-ca", "models/ca.tzf.gz")
vad_gz = hf_hub_download("TelegramMessenger/TinyASR", "models/silero_vad.onnx.gz")

with TemporaryDirectory() as tmp:
    vad = Path(tmp) / "vad.onnx"
    vad.write_bytes(gzip.decompress(Path(vad_gz).read_bytes()))
    model = Model(pack, vad=str(vad), offline=True)
    print(model.transcribe("recording.wav", language="ca").text)
```

## Training and evaluation

We fine-tune [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) on the training splits of Common Voice Catalan 28 and ParlamentParla v3 (2,858 hours). Common Voice dev is for validation. We select checkpoints by mean WER on FLEURS and OpenSLR-69 across both decoding modes.

See [fresh training on a second machine, recovery and publishing](TRAINING.md), [evaluation](eval/README.md) and [planned improvements](improvemets.html).

**Contact:** Jordi Mas <jmas@softcatala.org>
