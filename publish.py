"""Build and optionally publish the best fully scored Catalan TinyASR model."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from statistics import mean

from adapt import REVISION
from eval.evaluate import FLEURS_REVISION

BASE = "TelegramMessenger/TinyASR"
REPO = "softcatala/tinyasr-ca"
MODES = ("streaming", "full-context")
SETS = ("fleurs_ca", "openslr69_ca")


def select(state, step=None):
    candidates = []
    for row in state.get("timed", []) + state.get("midpoints", []) + state["history"]:
        if row.get("evaluation") != "Complete" or not row.get("pack"):
            continue
        if row["step"] in state.get("fleurs_pending", []):
            continue
        if step is not None and row["step"] != step:
            continue
        scores = [row["scores"][mode][key] for mode in MODES for key in SETS]
        if not all(r["n"] == 400 and not r.get("num_errors") and
                   all(math.isfinite(r[k]) and r[k] >= 0 for k in ("wer", "cer")) for r in scores):
            continue
        value = mean(r["wer"] for r in scores)
        if abs(value - row["mean_wer"]) > 1e-6:
            raise ValueError("Stored mean does not match evaluation results")
        candidates.append((value, row["step"], row))
    if not candidates:
        raise ValueError("No matching complete 400-clip evaluation")
    return min(candidates, key=lambda x: x[:2])[2]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def catalan_notice():
    return next(line for line in Path(__file__).with_name("README.md").read_text().splitlines()
                if line.startswith("> **Avís:**"))


def python_sample():
    readme = Path(__file__).with_name("README.md").read_text()
    return readme[readme.index("### Python 3.12+"):readme.index("## Training and evaluation")].strip().replace("### Python 3.12+", "## Python 3.12+", 1)


def build(run, out, step):
    import torch
    from safetensors.torch import save_file, load_file

    state = json.loads((run / "training_status.json").read_text())
    if state.get("fleurs_revision") != FLEURS_REVISION:
        raise ValueError("Re-evaluate FLEURS with recording-specific audio paths first")
    row = select(state, step)
    step = row["step"]
    print(f"Selected step {step:,} · mean WER {row['mean_wer']:.4%}", flush=True)
    pack = run / row["pack"]
    checkpoint = pack.with_suffix("").with_suffix(".pt")
    weights = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if weights["batch_idx_train"] != step:
        raise ValueError("Unexpected checkpoint step")
    fp = out / "checkpoints/float32/ca"
    (fp / "tokenizer/ca").mkdir(parents=True)
    (out / "models").mkdir()
    for ext in ("model", "vocab"):
        name = "tokenizer." + ext
        shutil.copyfile(run / "tokenizer/ca" / name, fp / "tokenizer/ca" / name)
    shutil.copyfile(run / "recipe.json", fp / "recipe.json")
    shutil.copyfile(pack, out / "models/ca.tzf.gz")
    tensors = {k: v.detach().cpu().contiguous() for k, v in weights["model"].items()}
    safe = fp / "model.safetensors"
    save_file(tensors, safe)
    loaded = load_file(safe)
    if loaded.keys() != tensors.keys() or not all(torch.equal(t, loaded[k]) for k, t in tensors.items()):
        raise ValueError("Weights do not round-trip")
    # Re-export the public tensors and compare the raw runtime bytes.
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (fp / "tensor_order.json").write_text(json.dumps(list(tensors), indent=2) + "\n")
        (tmp / "tensor_order.json").symlink_to((fp / "tensor_order.json").resolve())
        (tmp / "initial.safetensors").symlink_to(safe.resolve())
        (tmp / "recipe.json").symlink_to((fp / "recipe.json").resolve())
        (tmp / "tokenizer").symlink_to((fp / "tokenizer").resolve())
        (tmp / "training_status.json").write_text(json.dumps(state))
        subprocess.run([sys.executable, Path(__file__).parent / "eval/export_initial.py", tmp], check=True)
        if gzip.decompress(pack.read_bytes()) != (tmp / "initial.tzf").read_bytes():
            raise ValueError("Re-export differs from the evaluated INT4 model")
    print(f"Verified {len(tensors)} tensors and byte-identical INT4 re-export", flush=True)
    license_file = run.parent / "donor/LICENSE"
    if not license_file.exists():
        from huggingface_hub import hf_hub_download
        license_file = Path(hf_hub_download(BASE, "LICENSE", revision=REVISION))
    shutil.copyfile(license_file, out / "LICENSE")
    metrics = dict(step=step, mean_wer=row["mean_wer"], scores=row["scores"],
                   base_model=BASE, revision=REVISION, fleurs_revision=FLEURS_REVISION, beam=4, training=state["datasets"])
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    (out / "README.md").write_text(model_card(metrics))
    files = sorted(f for f in out.rglob("*") if f.is_file())
    (out / "SHA256SUMS").write_text("".join(f"{sha(f)}  {f.relative_to(out)}\n" for f in files))
    return step


def model_card(row):
    step = row["step"]
    rows = []
    for mode in MODES:
        a, b = [row["scores"][mode][key] for key in SETS]
        rows.append(f"| {mode.capitalize()} | {a['wer']:.2%} | {a['cer']:.2%} | {b['wer']:.2%} | {b['cer']:.2%} |")
    cv = row["training"]["cv_train"]
    pp = [r for k, r in row["training"].items() if k != "cv_train"]
    return f"""---
license: apache-2.0
language:
- ca
library_name: tinyasr
pipeline_tag: automatic-speech-recognition
base_model: {BASE}
datasets:
- projecte-aina/parlament_parla_v3
tags:
- tinyasr
- zipformer
- catalan
- int4
---

# TinyASR Catalan

{catalan_notice()}

Catalan speech recognition on CPU · 60M parameters · Zipformer RNN-T · [INT4 pack](models/ca.tzf.gz) (~29 MB).

{python_sample()}

## Evaluation

Step **{step:,}** · **{row['mean_wer']:.2%} mean WER** across four equally weighted scores.

| Mode | FLEURS WER | FLEURS CER | OpenSLR-69 WER | OpenSLR-69 CER |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

[Softcatalà evaluation](https://github.com/Softcatala/ai-eval-catalan/tree/{row['fleurs_revision']}/asr) used 400 clips per dataset, mono 16 kHz audio, INT4 and beam width 4. Both sets informed checkpoint selection and were excluded from training. [Raw scores](metrics.json).

## Training

Adapted the shared encoder, Spanish RNN-T weights and tokenizer from [Telegram TinyASR](https://huggingface.co/{BASE}/tree/{REVISION}/checkpoints/float32/en-es-it-pt) for Catalan under [Apache 2.0](LICENSE).

| Training pool | Clips | Hours |
|---|---:|---:|
| [Common Voice Catalan 28](https://mozilladatacollective.com/datasets/cmxnwzw8j00hr06mnps18sggt) | {cv['clips']:,} | {cv['hours']:,.1f} |
| [ParlamentParla v3](https://huggingface.co/datasets/projecte-aina/parlament_parla_v3) · BSC, Projecte Aina, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | {sum(r['clips'] for r in pp):,} | {sum(r['hours'] for r in pp):,.1f} |

Only training splits were used. Common Voice dev served for validation. Check names and rare words carefully.

[FP32 weights, tokenizer and recipe](checkpoints/float32/ca) · [Training code](https://huggingface.co/{BASE}/tree/{REVISION}/train) · [Native inference](https://github.com/dkaraush/tinyasr/blob/main/INTEGRATION.md)

**Contact:** Jordi Mas <jmas@softcatala.org>
"""


def publish(out, step):
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    account = api.whoami()
    owner = REPO.split("/")[0]
    if owner != account["name"] and not any(org["name"] == owner for org in account["orgs"]):
        raise ValueError(f"Expected a Hugging Face account in {owner}")
    if not api.repo_exists(REPO):
        api.create_repo(REPO, private=False, exist_ok=False)
    info = api.model_info(REPO)
    existing = set(api.list_repo_files(REPO)) - {".gitattributes"}
    files = {str(p.relative_to(out)): p for p in out.rglob("*") if p.is_file()}
    if existing:
        if existing != files.keys() or info.private:
            raise ValueError("Unexpected existing repository contents or visibility")
        prior = json.loads(Path(hf_hub_download(REPO, "metrics.json", revision=info.sha)).read_text())
        if prior.get("base_model") != BASE or prior["mean_wer"] < json.loads((out / "metrics.json").read_text())["mean_wer"]:
            raise ValueError("Refusing to replace a different or better model")
    revision = info.sha
    if not existing or sha(Path(hf_hub_download(REPO, "SHA256SUMS", revision=revision))) != sha(out / "SHA256SUMS"):
        revision = api.upload_folder(repo_id=REPO, folder_path=out, revision="main", parent_commit=info.sha,
            commit_message=f"Publish TinyASR Catalan at step {step}").oid
    with tempfile.TemporaryDirectory() as cache:
        for name, path in files.items():
            remote = Path(hf_hub_download(REPO, name, revision=revision, cache_dir=cache))
            if sha(remote) != sha(path):
                raise ValueError(f"Remote file mismatch for {name}")
    if api.model_info(REPO, revision="main").sha != revision:
        raise ValueError("Remote main changed during verification")
    print(f"Verified https://huggingface.co/{REPO} at {revision}")
    return revision


def archive(out, root, revision):
    """Keep an immutable, verified local copy of each distinct published bundle."""
    import fcntl
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".archive.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        versions = {int(p.name[1:]): p for p in root.glob("v[0-9]*")
                    if p.is_dir() and p.name[1:].isdigit()}
        files = [f.relative_to(out) for f in out.rglob("*") if f.is_file()]
        # Documentation-only updates on main do not create new model versions.
        def model_manifest(directory):
            return [line for line in (directory / "SHA256SUMS").read_text().splitlines()
                    if not line.endswith("  README.md")]

        for directory in versions.values():
            if model_manifest(directory) == model_manifest(out):
                if any(sha(directory / f) != sha(out / f) for f in files
                       if str(f) not in ("README.md", "SHA256SUMS")):
                    raise ValueError(f"Local release changed at {directory}")
                return directory
        destination = root / f"v{max(versions, default=0)+1}"
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            staged = Path(tmp) / "release"
            shutil.copytree(out, staged)
            for path in files:
                (staged / path).chmod(0o644)
                if sha(staged / path) != sha(out / path):
                    raise ValueError(f"Copy failed for {path}")
            (staged / "huggingface-commit.txt").write_text(f"https://huggingface.co/{REPO}/tree/{revision}\n")
            staged.rename(destination)
        return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--step", type=int, help="Pin an evaluated step instead of selecting the best")
    parser.add_argument("--publish", action="store_true", help="Upload the verified model publicly")
    args = parser.parse_args()
    run = args.run.resolve()
    with tempfile.TemporaryDirectory(dir=run) as temp:
        out = Path(temp)
        step = build(run, out, args.step)
        destination = run / "releases" / f"step-{step}-{sha(out / 'SHA256SUMS')[:12]}"
        if not destination.exists():
            destination.parent.mkdir(exist_ok=True)
            out.rename(destination)
            out = destination
        elif (destination / "SHA256SUMS").read_bytes() != (out / "SHA256SUMS").read_bytes():
            raise ValueError(f"Different build exists at {destination}")
        print(destination, flush=True)
        if args.publish:
            public = Path(__file__).resolve().parent / "public"
            public.mkdir(exist_ok=True)
            revision = publish(out, step)
            print("Local release", archive(out, public, revision))
