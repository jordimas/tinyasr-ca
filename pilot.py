"""Prepare Common Voice and ParlamentParla and benchmark the training entry point."""
import argparse
from datetime import datetime
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

from train import select_rows
from parlament import prepare_parlament
from eval.evaluate import BENCHMARKS, check_fleurs

CORPUS = Path("ca")
TRAIN_CLIPS = 10000
DEV_CLIPS = 500
SEED = 42
DATASET = "cmxnwzw8j00hr06mnps18sggt"


def selected_paths(sample):
    speakers = set()
    paths = set()
    for row in select_rows(CORPUS, "train", TRAIN_CLIPS if sample else 0, SEED, set()):
        speakers.add(row["client_id"])
        paths.add(row["path"])
    dev = list(select_rows(CORPUS, "dev", DEV_CLIPS, SEED, speakers))
    if not paths or len(dev) != DEV_CLIPS:
        raise ValueError("Incomplete Common Voice splits")
    paths.update(row["path"] for row in dev)
    if sample:
        check = list(select_rows(CORPUS, "train", 226, SEED, set()))
        check_speakers = {row["client_id"] for row in check}
        paths.update(row["path"] for row in check)
        paths.update(row["path"] for row in select_rows(CORPUS, "dev", 26, SEED, check_speakers))
    return paths


def prepare_common_voice(sample):
    from datacollective import download_dataset

    archive = Path("data/common-voice-scripted-speech-28-0-catala-10b84c41.tar.gz")
    if not archive.is_file():
        archive = download_dataset(DATASET, download_directory="data")
    clips = CORPUS / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    wanted = None
    # The v28 archive stores both manifests before the first MP3.
    with tarfile.open(archive, "r|gz", bufsize=1024 * 1024) as stream:
        for member in stream:
            stream.members.clear()
            if not member.isfile():
                continue
            name = Path(member.name).name
            if name in ("train.tsv", "dev.tsv", "clip_durations.tsv"):
                target = CORPUS / name
            elif name.endswith(".mp3"):
                if wanted is None:
                    wanted = selected_paths(sample)
                if name not in wanted:
                    continue
                wanted.remove(name)
                target = clips / name
            else:
                continue
            temp = target.with_suffix(".tmp")
            with stream.extractfile(member) as src, temp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            temp.replace(target)
            if wanted is not None and len(wanted) % 500 == 0:
                print(f"{len(wanted)} clips remaining", flush=True)
                if not wanted:
                    return
    raise RuntimeError("Common Voice archive ended before all selected clips were extracted")


def prepare_eval(check):
    root = Path("benchmarks-check" if check else "benchmarks").resolve()
    root.mkdir(exist_ok=True)
    for _, directory, script in BENCHMARKS.values():
        destination = root / directory
        if (destination / "manifest.json").is_file():
            if directory == "fleurs_ca_test_400":
                check_fleurs(json.loads((destination / "manifest.json").read_text()))
            continue
        with tempfile.TemporaryDirectory(dir=root) as temp:
            # OpenSLR can resume its partial manifest. FLEURS needs a fresh directory.
            staged = Path(temp) / directory
            if script == "openslr69_dataset_preparation.py":
                staged = destination
            subprocess.run(
                [sys.executable, Path("/opt/softcatala/asr") / script, "--output-dir", staged,
                 "--num-samples", "2" if check else "400"],
                env=os.environ | {"PYTHONPATH": "/opt/prepare"}, check=True,
            )
            if directory == "fleurs_ca_test_400":
                check_fleurs(json.loads((staged / "manifest.json").read_text()))
            if staged != destination:
                staged.rename(destination)


def verify_cuda():
    import torch
    import k2

    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
    if not k2.with_cuda:
        raise RuntimeError("Install CUDA-enabled k2")
    x = torch.ones((512, 512), device="cuda", dtype=torch.float16)
    if not (x @ x == 512).all().item():
        raise RuntimeError("FP16 matrix multiplication failed")
    print("CUDA FP16 verified", flush=True)


def summarize(log, elapsed, peak):
    # Each message reports the preceding 50 batches. Skip batch zero and warm-up.
    records = []
    for line in log.read_text().splitlines():
        match = re.search(r"lang_mix .* over ([0-9.]+) h .*last 50 batches", line)
        if match:
            stamp = datetime.strptime(line[:23], "%Y-%m-%d %H:%M:%S,%f")
            records.append((stamp, float(match[1])))
    if len(records) < 3:
        raise RuntimeError("Missing training timing records")
    seconds = (records[-1][0] - records[1][0]).total_seconds()
    audio = sum(hours for _, hours in records[2:]) * 3600
    return {
        "total_seconds": round(elapsed, 2),
        "sampled_peak_gpu_mib": peak,
        "timed_batches": 50 * (len(records) - 2),
        "timed_seconds": round(seconds, 3),
        "audio_seconds": round(audio, 2),
        "audio_seconds_per_second": round(audio / seconds, 2),
    }


def benchmark(output):
    subprocess.run([sys.executable, __file__, "verify"], check=True)
    output.mkdir(parents=True, exist_ok=False)
    log = output / "train.log"
    command = [
        sys.executable, "-u", str(Path(__file__).with_name("train.py")),
        "--upstream", "/opt/upstream", "--icefall-root", "/opt/icefall",
        "--common-voice", str(CORPUS), "--output", str(output / "model"),
        "--parlament", "parlament-check",
        "--train-clips", str(TRAIN_CLIPS), "--dev-clips", str(DEV_CLIPS),
        "--seed", str(SEED), "--precision", "fp16", "--steps", "1000",
        "--max-duration", "300",
    ]
    print(f"Logging to {log}", flush=True)
    start = time.monotonic()
    peak = 0
    with log.open("w") as stream, (output / "gpu.csv").open("w") as stats:
        stats.write("elapsed_seconds,gpu_percent,memory_mib\n")
        with subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT) as proc:
            while proc.poll() is None:
                record = subprocess.check_output([
                    "nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ], text=True).strip()
                peak = max(peak, int(record.split(",")[1]))
                print(f"{time.monotonic() - start:.2f},{record}", file=stats, flush=True)
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    continue
            if proc.returncode:
                sys.exit(f"Training exited with {proc.returncode}. See {log}")
    result = summarize(log, time.monotonic() - start, peak)
    with gzip.open(output / "model/ca.tzf.gz") as pack:
        if pack.read(4) != b"TZF3":
            raise ValueError("Unexpected model format")
        while pack.read(1024 * 1024):
            pass
    report = json.dumps(result, indent=2)
    (output / "benchmark.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "prepare-check", "prepare-eval", "verify", "benchmark"])
    parser.add_argument("--output", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--check", action="store_true", help="Prepare two evaluation clips per dataset")
    args = parser.parse_args()
    if args.action in ("prepare", "prepare-check"):
        sample = args.action == "prepare-check"
        prepare_parlament(Path("parlament-check") if sample else Path("parlament"), 4 if sample else 0)
        prepare_common_voice(sample)
    elif args.action == "prepare-eval":
        prepare_eval(args.check)
    elif args.action == "verify":
        verify_cuda()
    else:
        benchmark(args.output)
