"""Transfer the Spanish RNN-T slot to Catalan and reuse verified audio manifests."""

import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import unicodedata

import training_status as status
from eval.evaluate import check_fleurs, FLEURS_REVISION
from train import configure_recipe, run

UPSTREAM = Path("/opt/upstream")
PACK = Path("checkpoints/float32/en-es-it-pt")
REVISION = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"
SCALE = 0.07
FREEZE = 100
DURATION = 100


def prepare():
    from huggingface_hub import snapshot_download

    snapshot_download(
        "TelegramMessenger/TinyASR",
        revision=REVISION,
        allow_patterns=[str(PACK / "tokenizer/*"), "models/en-es-it-pt.tzf.gz"],
        local_dir="donor",
    )


def initialize(source, output):
    import torch
    import sentencepiece as spm
    from sentencepiece import sentencepiece_model_pb2 as pb
    from safetensors.torch import load_file, save_file

    donor = Path("donor") / PACK / "tokenizer"
    cfg = json.loads((UPSTREAM / PACK / "config.json").read_text())
    assert cfg["text_config"]["lang.1"] == "es"
    model = pb.ModelProto.FromString((donor / "es/tokenizer.model").read_bytes())
    ca = pb.ModelProto.FromString((source / "tokenizer/ca/tokenizer.model").read_bytes())
    # Retain the donor BPE merges. Use identity normalization and include every
    # single character in the training alphabet, including Catalan punctuation.
    model.normalizer_spec.CopyFrom(ca.normalizer_spec)
    lookup = {p.piece: i for i, p in enumerate(model.pieces)}
    assert len(lookup) == 1024
    missing = sorted({p.piece for p in ca.pieces if len(p.piece) == 1} - lookup.keys())
    dest = output / "tokenizer/ca"
    dest.mkdir(parents=True)
    for char in missing:
        model.pieces.add(piece=char, score=-float(len(model.pieces)), type=1)
    model.trainer_spec.vocab_size = len(model.pieces)
    (dest / "tokenizer.model").write_bytes(model.SerializeToString())
    (dest / "tokenizer.vocab").write_text("".join(f"{p.piece}\t{p.score}\n" for p in model.pieces))
    tok = spm.SentencePieceProcessor(model_file=str(dest / "tokenizer.model"))
    if any(tok.unk_id() in tok.encode(c) for c in missing):
        raise RuntimeError("Tokenizer failed Catalan coverage check")

    # Shared IDs 0:32 and the complete Spanish block are copied exactly.
    # Seed additional symbols from a related Spanish letter where possible.
    weights = load_file(UPSTREAM / PACK / "model.safetensors")
    rows = list(range(32)) + list(range(1056, 2080))
    for char in missing:
        base = {"’": "'", "·": "l", "ç": "s", "Ç": "S"}.get(char, unicodedata.normalize("NFD", char)[0])
        rows.append(1056 + lookup[base] if base in lookup else 2)
    for name, value in list(weights.items()):
        if value.shape and value.shape[0] == 4128:
            tensor = value[rows].clone()
            # Discourage emitting new characters in place of their more common donors.
            if name.endswith(".bias"):
                tensor[1056:] -= 3.0
            weights[name] = tensor
    weights["lang_embed.weight"][0].copy_(weights["lang_embed.weight"][1])
    save_file(weights, output / "initial.safetensors")
    print("Catalan alphabet additions", len(missing), "vocabulary", len(model.pieces))
    return len(model.pieces)


def sample_manifest(original):
    def digest(data):
        return hashlib.sha256(json.dumps(
            data, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()).hexdigest()

    manifest = json.loads(original.read_text())
    expected = manifest.pop("sha256")
    if digest(manifest) != expected or len(manifest["records"]) != 400:
        raise ValueError(f"Invalid source evaluation manifest: {original}")
    if original.parent.name == "fleurs_ca_test_400":
        check_fleurs(manifest)
    manifest["records"] = manifest["records"][:12]
    manifest["sha256"] = digest(manifest)
    return manifest


def subset(source, output, state):
    # Deterministic sample across the entire training manifest, no dev/test audio.
    count = sum(x["clips"] for x in state["datasets"].values())
    chosen = set(random.Random(42).sample(range(count), 4800))
    stats = {k: dict(clips=0, hours=0.0) for k in state["datasets"]}
    with (
        gzip.open(source / "train.cuts.jsonl.gz", "rb") as f,
        gzip.open(output / "train.cuts.jsonl.gz", "wb") as dst,
    ):
        for i, line in enumerate(f):
            if i not in chosen:
                continue
            cut = json.loads(line)
            row = stats[cut["id"].split("-")[0]]
            row["clips"] += 1
            row["hours"] += cut["duration"] / 3600
            dst.write(line)
    assert sum(r["clips"] for r in stats.values()) == len(chosen)
    state["datasets"] = stats
    # Keep the same held-out validation split and run the real scorer on smaller sets.
    quick_sets(output, state)
    state["eval"]["datasets"] = str(output / "benchmarks")


def quick_sets(output, state):
    root = Path(state["eval"]["datasets"])
    for _, name, _ in status.BENCHMARKS.values():
        d = output / "benchmarks" / name
        d.mkdir(parents=True)
        (d / "audio").symlink_to(root / name / "audio")
        manifest = sample_manifest(root / name / "manifest.json")
        (d / "manifest.json").write_text(json.dumps(manifest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--source", type=Path, default=Path("full"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.prepare:
        return prepare()
    if not args.output:
        parser.error("Choose a new --output directory")
    source = args.source.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True)
    old = status.load(source)
    state = {k: old[k] for k in ("corpus", "datasets", "dev", "eval", "upstream", "chunk")}
    state.update(
        history=[],
        fleurs_revision=FLEURS_REVISION,
        epochs=1 if args.pilot else None,
        steps=None,
        precision="fp32",
        gpu="0",
        seed=42,
        sampler_seed=42,
        max_duration=DURATION,
        cooldown=1 if args.pilot else 0,
        lr_scale=SCALE,
        encoder_scale=0.1,
        freeze_steps=FREEZE,
        encoder_offset=100000,
    )
    training = UPSTREAM / "train"
    if "V5_ENCODER_OFFSET" not in (training / "zipformer_v9a/train.py").read_text():
        raise RuntimeError("Rebuild the pilot image")
    size = initialize(source, output)
    state["vocab_size"] = size
    recipe, state["chunk"] = configure_recipe(training, UPSTREAM / PACK, output, "fp32", size, 42)
    cfg = json.loads(recipe.read_text())
    cfg["env"].update(V5_ENCODER_OFFSET="100000", V5_ENCODER_SCALE="0.1", V5_FREEZE_STEPS=str(FREEZE))
    recipe.write_text(json.dumps(cfg, indent=2))
    status.save(output, state, "Preparing pilot sample" if args.pilot else "Preparing full training")
    os.link(source / "dev.cuts.jsonl.gz", output / "dev.cuts.jsonl.gz")
    if args.pilot:
        subset(source, output, state)
    else:
        quick_sets(output, state)
        state["quick_checks"] = True
        state["timed_start"] = time.time()
        os.link(source / "train.cuts.jsonl.gz", output / "train.cuts.jsonl.gz")
    (output / "mix.json").write_text(json.dumps({str(output / "train.cuts.jsonl.gz"): 1.0}))
    clips = sum(x["clips"] for x in state["datasets"].values())
    seconds = sum(x["hours"] * 3600 for x in state["datasets"].values())
    print("Training clips", clips, "hours", seconds / 3600)
    env = os.environ | dict(
        TINYASR_STATUS=str(Path(status.__file__).resolve()),
        TINYASR_EPOCHS="1",
        TINYASR_PASS_SECONDS=str(seconds),
        TINYASR_HALF_CLIPS=str((clips + 1) // 2),
    )
    if not args.pilot:
        env["TINYASR_EARLY_STOP"] = "1"
    status.save(output, state, "Training epoch 1")
    if not args.pilot:
        status.start_checks(output)
        status.start_timed_worker(output)
    try:
        run(
            training / "run.py",
            "--icefall-root",
            "/opt/icefall",
            "--config",
            recipe,
            "--exp-dir",
            output / "experiment",
            "--tok-dir",
            output / "tokenizer",
            "--mix",
            output / "mix.json",
            "--dev",
            output / "dev.cuts.jsonl.gz",
            "--langs",
            "ca",
            "--gpus",
            0,
            "--init",
            output / "initial.safetensors",
            "--partial-init",
            "--start-step",
            1,
            "--end-step",
            math.ceil(seconds / DURATION) + 1,
            "--max-duration",
            DURATION,
            "--lr-scale",
            SCALE,
            "--save-every",
            100 if args.pilot else 500,
            "--cooldown",
            1,
            env=env,
        )
        state = status.load(output)
        if not state["history"] or not all(status.complete_epoch(state, r) for r in state["history"]):
            raise RuntimeError("Incomplete coverage or evaluation")
        if not args.pilot and not state.get("stop"):
            raise RuntimeError("Missing early stopping decision")
    except BaseException:
        status.save(output, status.load(output), "Training interrupted")
        raise
    status.save(
        output,
        state,
        "Pilot complete" if args.pilot else "Stopped · full-epoch mean WER did not improve",
    )


if __name__ == "__main__":
    main()
