#!/usr/bin/env python3
"""Fine-tune and export a Catalan TinyASR model from Common Voice and ParlamentParla."""
import argparse
import csv
import heapq
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import unicodedata

import parlament
import training_status as status


STACK_ARGS = (
    "num_encoder_layers", "downsampling_factor", "feedforward_dim", "num_heads",
    "encoder_dim", "query_head_dim", "value_head_dim", "pos_head_dim", "cnn_module_kernel",
)


def run(script, *args, env=None):
    subprocess.run([sys.executable, str(script), *map(str, args)], env=env, check=True)


def select_rows(source, split, limit, seed, excluded_speakers):
    with (source / f"{split}.tsv").open(encoding="utf-8", newline="") as stream:
        # Common Voice uses literal quotes in sentences. CSV quoting merges some rows.
        rows = csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        selected = (row for row in rows if row["client_id"] not in excluded_speakers)
        if limit:
            # Uniformly sample the split without retaining the full TSV in memory.
            rng = random.Random(seed)
            sample = []
            for index, row in enumerate(selected):
                if index < limit:
                    sample.append(row)
                else:
                    slot = rng.randrange(index + 1)
                    if slot < limit:
                        sample[slot] = row
            selected = sample
        yield from selected


def cv_recordings(source, split, limit, seed, excluded):
    for row in select_rows(source, split, limit, seed, excluded):
        yield source / "clips" / row["path"], row["sentence"], row["client_id"]


def spaced(name, records, size):
    # Interleave sources proportionally without loading the audio manifest into RAM.
    for index, record in enumerate(records):
        yield index / size, name, record


def write_cuts(manifest, sources, transcripts=None, progress=None):
    from lhotse import CutSet, Recording, SupervisionSegment

    speakers = set()
    stats = {name: {"clips": 0, "hours": 0.0} for name in sources}
    streams = [spaced(name, records, size) for name, (records, size) in sources.items()]
    with CutSet.open_writer(manifest) as writer:
        for index, (_, name, (path, sentence, speaker)) in enumerate(heapq.merge(*streams), 1):
            text = " ".join(unicodedata.normalize("NFC", sentence).split())
            text = text.replace("ŀ", "l·").replace("Ŀ", "L·")
            if not text:
                raise ValueError(f"Empty transcript for {path}")
            uid = f"{name}-{path.stem}"
            if path.suffix.lower() == ".mp3":
                # MP3 headers can overstate the length by more than Lhotse's
                # tolerance. Measure with the same decoder used by the loader.
                import soundfile as sf
                from lhotse.audio import AudioSource
                audio, rate = sf.read(path, dtype="float32", always_2d=True)
                frames, channels = audio.shape
                if not frames:
                    raise ValueError(f"Empty audio for {path}")
                recording = Recording(
                    id=uid, sources=[AudioSource(type="file", channels=list(range(channels)),
                                                source=str(path))],
                    sampling_rate=rate, num_samples=frames, duration=frames / rate,
                )
            else:
                recording = Recording.from_file(path, recording_id=uid)
            recording = recording.resample(16000)
            cut = recording.to_cut()
            if recording.num_channels > 1:
                cut = cut.to_mono()[0]
            cut.id = uid
            cut.supervisions = [SupervisionSegment(
                id=uid, recording_id=uid, start=0, duration=cut.duration,
                text=text, language="ca", channel=cut.channel,
            )]
            writer.write(cut)
            if transcripts is not None:
                transcripts.write(text + "\n")
            if speaker:
                speakers.add(speaker)
            stats[name]["clips"] += 1
            stats[name]["hours"] += cut.duration / 3600
            if progress and index % 25000 == 0:
                progress(index, stats)
    for name, row in stats.items():
        if not row["clips"]:
            raise ValueError(f"Empty split: {name}")
        print(f"{name}: {row['clips']} clips, {row['hours']:.3f} hours", flush=True)
    return stats, speakers


def prepare_data(args, corpus, output):
    cv = cv_recordings(corpus, "train", args.train_clips, args.seed, set())
    with (corpus / "train.tsv").open("rb") as stream:
        cv_size = args.train_clips or sum(1 for _ in stream) - 1
    sources = {"cv_train": (cv, cv_size)}
    root = args.parlament.resolve()
    for split in parlament.SPLITS:
        with (root / f"{split}.jsonl").open() as stream:
            size = sum(1 for _ in stream)
        sources[split] = parlament.recordings(root, split), size
    manifest = output / "train.cuts.jsonl.gz"
    total = sum(size for _, size in sources.values())

    def progress(index, stats):
        state = status.load(output)
        state["datasets"] = stats
        phase = f"Preparing manifests · {index:,} of {total:,} training clips"
        print(phase, flush=True)
        status.save(output, state, phase)

    with (output / "transcripts.txt").open("w", encoding="utf-8") as text:
        stats, speakers = write_cuts(manifest, sources, text, progress)
    stats["cv_train"]["speakers"] = len(speakers)
    (output / "mix.json").write_text(json.dumps({str(manifest): 1.0}))
    dev = cv_recordings(corpus, "dev", args.dev_clips, args.seed, speakers)
    validation, dev_speakers = write_cuts(output / "dev.cuts.jsonl.gz", {"cv_dev": (dev, 1)})
    validation["cv_dev"]["speakers"] = len(dev_speakers)
    return stats, validation["cv_dev"]


def configure_recipe(training, checkpoint_dir, output, precision, vocab_size, seed):
    config = json.loads((training / "recipes/zipformer_tdt.json").read_text())
    source = json.loads((checkpoint_dir / "config.json").read_text())
    if source["architecture"] != "zipformer" or source["format"] != "TZF3":
        raise ValueError("Expected the en-es-it-pt Zipformer TZF3 checkpoint config")
    runtime = source["runtime_config"]
    args = config["args"]
    for name in STACK_ARGS:
        args[name.replace("_", "-")] = ",".join(
            str(runtime[f"{name}.{i}"]) for i in range(runtime["n_stacks"])
        )
    args.update({
        "seed": seed, "pos-dim": runtime["pos_dim"], "decoder-dim": runtime["decoder_dim"],
        "joiner-dim": runtime["joiner_dim"], "context-size": runtime["context"],
        # The source checkpoint uses the convolutional RNN-T decoder.
        "lstm-hidden": 0, "tdt-durations": "",
        "use-bf16": int(precision == "bf16"), "use-fp16": int(precision == "fp16"),
    })
    config["tokenizer_size"] = vocab_size
    # The recipe adds the English block to every mask. Give that lookup the
    # same block as Catalan, while emitting only the single Catalan language.
    config.setdefault("env", {}).update(V5_OWN_PIECES="ca", V5_TOK_ALIAS="en:ca",
                                        V5_SAMPLER_SEED=str(seed))
    path = output / "recipe.json"
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return path, runtime["chunk"]


def seed_encoder(checkpoint_dir, output):
    from safetensors.torch import load_file, save_file

    weights = load_file(checkpoint_dir / "model.safetensors")
    encoder = {
        name: tensor for name, tensor in weights.items()
        if name.startswith(("encoder.", "encoder_embed."))
    }
    if len(encoder) < 100:
        raise ValueError("Source checkpoint is missing the Zipformer encoder")
    save_file(encoder, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True, help="TelegramMessenger/TinyASR snapshot")
    parser.add_argument("--common-voice", type=Path, required=True, help="Extracted ca/ with train.tsv, dev.tsv, and clips/")
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--index-only", action="store_true", help="Build manifests and tokenizer only")
    parser.add_argument("--icefall-root", type=Path)
    parser.add_argument("--parlament", type=Path, default=Path("parlament"))
    parser.add_argument("--train-clips", type=int, default=0, help="0 uses the whole training split")
    parser.add_argument("--dev-clips", type=int, default=500, help="0 uses the whole dev split")
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument("--epochs", type=int, default=1)
    schedule.add_argument("--early-stop", action="store_true",
                          help="Train until mean Softcatalà WER stops improving")
    parser.add_argument("--steps", type=int, help="Optional fixed step count for pilot runs")
    parser.add_argument("--harness", type=Path, default=Path("/opt/softcatala/asr"))
    parser.add_argument("--library", type=Path, default=Path("/opt/libtinyasr.so"))
    parser.add_argument("--datasets", type=Path, default=Path("benchmarks"))
    parser.add_argument("--eval-python", default=sys.executable, help="Python environment for Softcatalà")
    parser.add_argument("--skip-eval", action="store_true", help="Report training metrics only")
    parser.add_argument("--cooldown", type=int, default=250)
    parser.add_argument("--max-duration", type=int, default=300, help="Audio seconds per batch")
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="fp32")
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.early_stop and (args.skip_eval or args.steps is not None):
        parser.error("--early-stop requires full epochs and Softcatalà evaluation")
    if args.epochs < 1 or (args.steps is not None and args.steps < 1):
        parser.error("Epochs and steps must be positive")
    if (args.cooldown < 1 or (args.steps and args.cooldown > args.steps * args.epochs)
            or min(args.train_clips, args.dev_clips) < 0):
        parser.error("Require 0 < cooldown <= total steps and nonnegative clip limits")
    if args.max_duration <= 0 or args.vocab_size <= 0:
        parser.error("Batch duration and vocabulary size must be positive")

    training = args.upstream.resolve() / "train"
    source = args.upstream.resolve() / "checkpoints/float32/en-es-it-pt"
    corpus = args.common_voice.resolve()
    output = args.output.resolve()
    for path in (source / "config.json", source / "model.safetensors",
                 training / "run.py", corpus / "train.tsv", corpus / "dev.tsv", corpus / "clips"):
        if not path.exists():
            parser.error(f"Missing {path}")
    if output.exists():
        parser.error(f"Choose a new output directory: {output}")
    import torch

    if not args.index_only and not torch.cuda.is_available():
        parser.error("TinyASR training requires a working CUDA PyTorch environment")

    trainer = training / "zipformer_v9a/train.py"
    if not trainer.exists() or "V5_SAMPLER_SEED" not in trainer.read_text():
        parser.error("Apply tinyasr.patch to the upstream snapshot or rebuild the pilot image")
    output.mkdir(parents=True)
    recipe, chunk = configure_recipe(training, source, output, args.precision, args.vocab_size, args.seed)
    datasets = {name: {"clips": 0, "hours": 0.0} for name in ("cv_train", *parlament.SPLITS)}
    state = {
        "epochs": None if args.early_stop else args.epochs, "steps": args.steps,
        "cooldown": 0 if args.early_stop else args.cooldown,
        "precision": args.precision, "max_duration": args.max_duration,
        "vocab_size": args.vocab_size, "seed": args.seed, "sampler_seed": args.seed, "chunk": chunk,
        "gpu": args.gpus, "corpus": str(corpus), "datasets": datasets, "dev": {"clips": 0, "hours": 0.0},
        "upstream": str(args.upstream.resolve()), "history": [],
        "eval": None if args.skip_eval else {
            "python": args.eval_python, "datasets": str(args.datasets.resolve()),
            "library": str(args.library.resolve()), "harness": str(args.harness.resolve()),
        },
    }
    status.save(output, state, "Preparing manifests · totals available after indexing")
    try:
        datasets, dev_stats = prepare_data(args, corpus, output)
    except BaseException:
        status.save(output, state, "Manifest preparation failed")
        raise
    seconds = sum(row["hours"] for row in datasets.values()) * 3600
    batches = math.ceil(seconds / (args.max_duration * len(args.gpus.split(","))))
    total_steps = (args.steps or batches) * args.epochs
    args.cooldown = min(args.cooldown, total_steps)
    state.update(datasets=datasets, dev=dev_stats, cooldown=0 if args.early_stop else args.cooldown)
    status.save(output, state, "Preparing tokenizer and training data")
    try:
        train(args, training, source, output, recipe, total_steps, seconds)
    except BaseException:
        status.save(output, status.load(output), "Training interrupted")
        raise
    if args.index_only:
        return
    state = status.load(output)
    history = state["history"]
    expected = sum(row["clips"] for row in datasets.values())
    if not args.early_stop and len(history) != args.epochs:
        status.save(output, state, "Incomplete epoch history")
        raise RuntimeError("Incomplete epoch history")
    if args.steps is None and "," not in args.gpus and any(row["clips"] != expected for row in history):
        status.save(output, state, "Incomplete data coverage")
        raise RuntimeError(f"Expected {expected} clips in every epoch")
    if any(row["evaluation"] == "Failed" for row in history):
        status.save(output, state, "Evaluation failed")
        raise RuntimeError(f"Softcatalà evaluation failed. See {output / 'training_status.html'}")
    if args.early_stop:
        if not state.get("stop"):
            raise RuntimeError("Early stopping decision missing")
        status.save(output, state, f"Stopped at epoch {len(history)} · mean WER did not improve")
    else:
        status.save(output, state, "Complete")


def train(args, training, source, output, recipe, total_steps, seconds):
    mix = output / "mix.json"
    dev = output / "dev.cuts.jsonl.gz"
    transcripts = output / "transcripts.txt"
    tokens = output / "tokenizer"
    run(training / "train_tokenizer.py", "--text", transcripts, "--output-dir", tokens / "ca",
        "--size", args.vocab_size)
    if args.index_only:
        status.save(output, status.load(output), "Index ready")
        return
    init = output / "encoder.safetensors"
    seed_encoder(source, init)
    experiment = output / "experiment"
    icefall = ["--icefall-root", args.icefall_root.resolve()] if args.icefall_root else []
    status.save(output, status.load(output), "Training epoch 1" if args.early_stop else f"Training epoch 1 of {args.epochs}")
    env = os.environ | {"TINYASR_STATUS": str(Path(status.__file__).resolve()),
                        "TINYASR_EPOCHS": str(args.epochs)}
    if args.steps is None:
        env["TINYASR_PASS_SECONDS"] = str(seconds)
        if not args.skip_eval:
            clips = sum(row["clips"] for row in status.load(output)["datasets"].values())
            env["TINYASR_HALF_CLIPS"] = str((clips + 1) // 2)
    if args.early_stop:
        env["TINYASR_EARLY_STOP"] = "1"
    # Partial init resets the upstream step to zero and uses end minus start.
    run(training / "run.py", *icefall, "--config", recipe, "--exp-dir", experiment,
        "--tok-dir", tokens, "--mix", mix, "--dev", dev, "--langs", "ca", "--gpus", args.gpus,
        "--init", init, "--partial-init", "--start-step", 1, "--end-step", total_steps + 1,
        "--cooldown", args.cooldown, "--max-duration", args.max_duration, env=env)


if __name__ == "__main__":
    main()
