"""Re-score only FLEURS after the Softcatalà recording-name correction."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import wave

FLEURS = "fleurs_ca_test_400"
SLR = "openslr69_ca_eval_400"
MODES = ("streaming", "full-context")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def validate(root, old):
    data = json.loads((root / FLEURS / "manifest.json").read_text())
    prior = json.loads((old / FLEURS / "manifest.json").read_text())
    expected = data.pop("sha256")
    if prior.pop("sha256") != digest(prior):
        raise ValueError("Invalid original manifest")
    if digest(data) != expected or data["dataset"] != prior["dataset"]:
        raise ValueError("Invalid manifest or dataset revision")
    records = data["records"]
    if len(records) != 400 or len({r["audio"] for r in records}) != 400:
        raise ValueError("Expected 400 distinct FLEURS recording paths")
    hashes = set()
    for row, original in zip(records, prior["records"], strict=True):
        if any(row[k] != original[k] for k in ("reference", "id", "duration_s")):
            raise ValueError("FLEURS order, duration or reference changed")
        with wave.open(str(root / FLEURS / row["audio"])) as wav:
            if wav.getframerate() != 16000 or abs(wav.getnframes()/16000 - row["duration_s"]) > .00001:
                raise ValueError(row["audio"])
            hashes.add(hashlib.sha256(wav.readframes(wav.getnframes())).digest())
    if len(hashes) != 400:
        raise ValueError("Duplicate FLEURS waveform")
    print(f"{len(hashes)} distinct waveforms, 400 verified paths, manifest {expected}", flush=True)
    for link, target in [(root / SLR, old / SLR), (root / "sample" / FLEURS / "audio", root / FLEURS / "audio")]:
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(os.path.relpath(target, link.parent))
    data["records"] = records[:12]
    data["sha256"] = digest(data)
    target = root / "sample" / FLEURS / "manifest.json"
    temp = target.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(data))
    temp.replace(target)


def evaluate(task):
    name, pack, lang, mode, n = task
    out = results / name
    out.mkdir(parents=True, exist_ok=True)
    root = datasets if n == 400 else datasets / "sample"
    modes = MODES if mode == "both" else (mode,)
    def check(m):
        path = out / f"tinyasr-{lang}-{m}.json"
        if not path.exists():
            return False
        score = json.loads(path.read_text())["benchmarks"]["fleurs_ca"]
        return (score["n"] == n and not score.get("num_errors") and
                all(math.isfinite(score[k]) and score[k] >= 0 for k in ("wer", "cer")))
    if all(check(m) for m in modes):
        return
    print("Scoring", name, flush=True)
    with (out / "eval.log").open("w") as log:
        subprocess.run([sys.executable, Path(__file__).with_name("evaluate.py"),
                        "--model", pack, "--language", lang, "--benchmark", "fleurs",
                        "--mode", mode, "--harness", "/opt/softcatala/asr",
                        "--library", "/opt/libtinyasr.so",
                        "--vad", "/opt/upstream/models/silero_vad.onnx.gz",
                        "--datasets", root, "--output", out],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    if not all(check(m) for m in modes):
        raise RuntimeError(f"Incomplete evaluation of {name}")
    print("Complete", name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--datasets", type=Path, default=Path("benchmarks-42d0c54"))
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--group", choices=("full", "small"), default="full")
    args = parser.parse_args()
    run = args.run.resolve()
    datasets = args.datasets.resolve()
    results = run / "rescore-42d0c54"
    results.mkdir(exist_ok=True)
    validate(datasets, Path("benchmarks").resolve())
    state = json.loads((run / "training_status.json").read_text())
    tasks = []
    pilot = args.pilot.resolve() if args.pilot else None
    stock = Path("donor/models/en-es-it-pt.tzf.gz").resolve()
    if args.group == "full":
        rows = state["history"] + state.get("midpoints", []) + state.get("timed", [])
        for r in sorted(rows, key=lambda r: r.get("mean_wer", math.inf)):
            if r.get("pack") and r["step"] in state["fleurs_pending"]:
                tasks.append((str(r["step"]), run / r["pack"], "ca", "both", 400))
        if pilot and (pilot / "stock-400").exists():
            tasks += [("stock-400", stock, "es", "both", 400),
                      ("initial-400", pilot / "initial.tzf", "ca", "both", 400)]
    else:
        for p in sorted((run / "quick/experiment").glob("epoch-*.tzf.gz")):
            key = p.name.split(".")[0]
            if key in state["quick_pending"]:
                tasks.append(("quick-" + key, p, "ca", "full-context", 12))
        if pilot and (pilot / "stock").exists():
            tasks += [("stock", stock, "es", "both", 12),
                      ("initial", pilot / "initial.tzf", "ca", "both", 12)]
        if pilot:
            for epoch in ("0.5", "1"):
                tasks.append(("pilot-" + epoch, pilot / f"experiment/epoch-{epoch}.tzf.gz", "ca", "both", 12))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(evaluate, tasks))
