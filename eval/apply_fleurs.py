"""Activate the corrected cache between evaluations and merge CPU scores as they arrive."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import training_status as status
from eval.evaluate import FLEURS_REVISION
from eval.rescore_fleurs import FLEURS, MODES, validate


def archive(path, target):
    if not target.exists():
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, target)


def replace(path, text):
    temp = path.with_suffix(path.suffix + ".new")
    temp.write_text(text)
    temp.replace(path)


def merge(results, name, folder, count, lang="ca", modes=MODES):
    files = [f"tinyasr-{lang}-{mode}.json" for mode in modes]
    if not all((results / name / file).is_file() for file in files):
        return None
    merged = {}
    for mode, file in zip(modes, files):
        old = json.loads((folder / file).read_text())
        new = json.loads((results / name / file).read_text())
        if old["model"] != new["model"] or old["model"] != Path(file).stem:
            raise ValueError(f"Unexpected model for {name}")
        score = new["benchmarks"]["fleurs_ca"]
        for row in (score, old["benchmarks"]["openslr69_ca"]):
            if (row["n"] != count or row.get("num_errors") or
                    any(not 0 <= row[k] < math.inf for k in ("wer", "cer"))):
                raise ValueError(f"Invalid scores for {name}")
        old["benchmarks"]["fleurs_ca"] = score
        old.update(fleurs_revision=FLEURS_REVISION, fleurs_evaluated_at=new["evaluated_at"])
        merged[mode] = old
    for mode, file in zip(modes, files):
        archive(folder / file, results / "previous" / name / file)
        replace(folder / file, json.dumps(merged[mode], indent=2))
    return {k: v["benchmarks"] for k, v in merged.items()}


def activate(output, state, datasets, pilot):
    backup = output / "before-fleurs-42d0c54"
    archive(output / "training_status.json", backup / "training_status.json")
    archive(output / "training_status.html", backup / "training_status.html")
    sample = output / "benchmarks" / FLEURS
    if sample.is_dir() and not sample.is_symlink():
        sample.rename(backup / FLEURS)
    if not sample.exists():
        sample.parent.mkdir(exist_ok=True)
        sample.symlink_to(datasets / "sample" / FLEURS)
    state["fleurs_revision"] = FLEURS_REVISION
    state["eval"]["datasets"] = str(output / "benchmarks" if pilot else datasets)
    state["fleurs_pending"] = [r["step"] for group in ("history", "midpoints", "timed")
                               for r in state.get(group, []) if r.get("pack")]
    if not pilot:
        state["quick_pending"] = [p.name.split(".")[0] for p in
                                  (output / "quick/experiment").glob("epoch-*.tzf.gz")]
        if state["quick_pending"]:
            archive(output / "quick/index.html", backup / "quick.html")


def update(output, datasets, results, pilot, start):
    with (output / ".status.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = status.load(output)
        original = json.dumps(state)
        if state.get("fleurs_revision") != FLEURS_REVISION:
            if not start:
                raise ValueError("Run with --activate first")
            activate(output, state, datasets, pilot)
        pending = state.get("fleurs_pending", [])
        for group in ("history", "midpoints", "timed"):
            for row in state.get(group, []):
                step = row["step"]
                if step not in pending or row["evaluation"] != "Complete":
                    continue
                key = step if group == "timed" else row["epoch"]
                root = output / "timed" if group == "timed" else output
                name = f"pilot-{key}" if pilot else str(step)
                scores = merge(results, name, root / f"eval/epoch-{key}", 12 if pilot else 400)
                if scores:
                    status.record_scores({"epochs": 1}, row, scores)
                    row["fleurs_revision"] = FLEURS_REVISION
                    pending.remove(step)
                    print(name, f'{row["mean_wer"]:.4%}')
        if not pilot:
            epochs = [r for r in state["history"] if status.complete_epoch(state, r)]
            if epochs and all(r["step"] not in pending for r in epochs):
                best = min(epochs, key=lambda r: r["mean_wer"])
                state.update(best_epoch=best["epoch"], best_wer=best["mean_wer"])
            for key in list(state.get("quick_pending", [])):
                scores = merge(results, "quick-" + key, output / "quick/eval" / key,
                               12, modes=("full-context",))
                if scores:
                    page = output / "quick/index.html"
                    step = int(key.split("-")[-1])
                    rows = scores["full-context"]
                    a, b = (rows[k]["wer"] for k in ("fleurs_ca", "openslr69_ca"))
                    flag = "ALERT" if min(a, b) >= .95 else "OK"
                    line = f"Step {step:,} · FLEURS {a:.2%} · OpenSLR {b:.2%} · {flag}"
                    replace(page, re.sub(f"Step {step:,} · [^<]+", line, page.read_text()))
                    state["quick_pending"].remove(key)
        if json.dumps(state) != original:
            status.save(output, state, state["phase"])
        print(output, "pending", pending, state.get("quick_pending", []))
        return bool(pending or state.get("quick_pending"))


def baselines(pilot, results):
    pending = False
    for suffix, n in (("", 12), ("-400", 400)):
        names = ["stock" + suffix, "initial" + suffix]
        if not all((pilot / name).is_dir() for name in names):
            continue
        if not suffix and status.load(pilot).get("fleurs_pending"):
            pending = True
            continue
        if not all((results / name / f"tinyasr-{lang}-{mode}.json").exists()
                   for name, lang in zip(names, ("es", "ca")) for mode in MODES):
            pending = True
            continue
        for name, lang in zip(names, ("es", "ca")):
            merge(results, name, pilot / name, n, lang)
        report = pilot / f"baseline{suffix}.md"
        if report.exists():
            archive(report, results / "previous" / report.name)
        cmd = [sys.executable, Path(__file__).with_name("compare_baseline.py"), pilot]
        replace(report, subprocess.check_output(cmd + (["--full"] if suffix else []), text=True))
    return pending


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--datasets", type=Path, default=Path("benchmarks-42d0c54"))
    parser.add_argument("--activate", action="store_true")
    parser.add_argument("--watch", action="store_true", help="Merge new results every five minutes")
    args = parser.parse_args()
    datasets = args.datasets.resolve()
    if args.activate:
        validate(datasets, Path("benchmarks").resolve())
    results = args.run.resolve() / "rescore-42d0c54"
    while True:
        pending = update(args.run.resolve(), datasets, results, False, args.activate)
        if args.pilot:
            pending |= update(args.pilot.resolve(), datasets, results, True, args.activate)
            pending |= baselines(args.pilot, results)
        print("Pending evaluations" if pending else "All results merged")
        if not pending or not args.watch:
            break
        time.sleep(300)
