"""Publish each completed Zipformer epoch and score its exported Catalan pack."""
from datetime import datetime, timezone
import gzip
from html import escape
import json
import math
import os
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys

from eval.evaluate import BENCHMARKS

MODES = ("streaming", "full-context")


def load(output):
    return json.loads((output / "training_status.json").read_text(encoding="utf-8"))


def save(output, state, phase):
    state["phase"] = phase
    state["updated"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    for extension, content in (("json", json.dumps(state, indent=2)), ("html", render(state))):
        destination = output / f"training_status.{extension}"
        temp = destination.with_suffix(f".{extension}.tmp")
        temp.write_text(content, encoding="utf-8")
        temp.replace(destination)


def export(output, state, epoch):
    raw = output / "ca.tzf"
    env = os.environ | {
        "V5_LANGS": "ca", "V5_OWN_PIECES": "ca", "V5_TOK_ALIAS": "en:ca",
        "V5_TOK_SIZE": str(state["vocab_size"]), "DROP_LANGS": "", "HEAD": "",
    }
    exporter = Path(state["upstream"]) / "train/support/export_tzf2.py"
    subprocess.run([
        sys.executable, str(exporter), output / f"experiment/epoch-{epoch}.pt",
        output / "tokenizer", raw, "all=4g64,join=8,dec=8,embed=8", str(state["chunk"]),
    ], env=env, check=True)
    # Icefall prunes checkpoint-<step>.pt files. Keep exports with the durable epoch files.
    pack = output / f"experiment/epoch-{epoch}.tzf.gz"
    temp = pack.with_suffix(".gz.tmp")
    with raw.open("rb") as data, temp.open("wb") as compressed:
        with gzip.GzipFile(filename="", fileobj=compressed, mode="wb", mtime=0) as gz:
            shutil.copyfileobj(data, gz)
    temp.replace(pack)
    raw.unlink()
    latest = output / "ca.tzf.gz"
    temp = latest.with_suffix(".gz.tmp")
    shutil.copyfile(pack, temp)
    temp.replace(latest)
    print(f"Exported {pack}", flush=True)
    return pack


def score(output, state, epoch, pack, *, quick=False):
    config = state["eval"]
    directory = output / "eval" / f"epoch-{epoch}"
    directory.mkdir(parents=True, exist_ok=True)
    command = [
        config["python"], Path(__file__).parent / "eval/evaluate.py",
        "--model", pack, "--vad", Path(state["upstream"]) / "models/silero_vad.onnx.gz",
        "--harness", config["harness"], "--library", config["library"],
        "--datasets", config["datasets"], "--output", directory,
    ]
    if quick:
        command.extend(["--mode", "full-context"])
    # Keep trainer-specific dependencies out of the CPU evaluator.
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["CUDA_VISIBLE_DEVICES"] = ""
    with (directory / "eval.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
    scores = {}
    for mode in (("full-context",) if quick else MODES):
        result = directory / f"tinyasr-ca-{mode}.json"
        scores[mode] = json.loads(result.read_text(encoding="utf-8"))["benchmarks"]
        for key, _, _ in BENCHMARKS.values():
            row = scores[mode][key]
            if row.get("num_errors") or row["n"] <= 0 or (quick and row["n"] != 12) or (not quick and state["epochs"] is None and row["n"] != 400):
                raise ValueError(f"Incomplete results for {key}")
            if any(not math.isfinite(row[m]) or row[m] < 0 for m in ("wer", "cer")):
                raise ValueError(f"Invalid scores for {key}")
    return scores


def complete_epoch(state, row):
    if row.get("midpoint") or not row.get("pack"):
        return False
    if row.get("evaluation") != ("Complete" if state["eval"] else "Disabled"):
        return False
    if state["steps"] is None and state.get("datasets") and "," not in state["gpu"]:
        return row.get("clips") == sum(s["clips"] for s in state["datasets"].values())
    return True


def record_scores(state, metrics, scores):
    metrics["scores"] = scores
    metrics["evaluation"] = "Complete"
    # The harness writes WER as a fraction rounded to four decimal places.
    metrics["mean_wer"] = round(mean(scores[mode][key]["wer"]
                                     for mode in MODES for key, _, _ in BENCHMARKS.values()), 6)
    if state["epochs"] is None and complete_epoch(state, metrics):
        if metrics["mean_wer"] < state.get("best_wer", math.inf):
            state["best_epoch"] = metrics["epoch"]
            state["best_wer"] = metrics["mean_wer"]
        else:
            state["stop"] = True


def finish_epoch(output, metrics):
    state = load(output)
    epoch = metrics["epoch"]
    midpoint = epoch % 1 != 0
    if midpoint:
        metrics["midpoint"] = True
        state.setdefault("midpoints", []).append(metrics)
    else:
        state["history"].append(metrics)
    metrics["evaluation"] = "Pending" if state["eval"] else "Disabled"
    save(output, state, f"Exporting epoch {epoch}")
    pack = export(output, state, epoch)
    metrics["pack"] = str(pack.relative_to(output))
    if midpoint and state.get("timed_start"):
        metrics["evaluation"] = "Queued"
        save(output, state, f"Training epoch {math.ceil(epoch)} · second half")
        return
    if state["eval"]:
        save(output, state, f"Evaluating epoch {epoch} with Softcatalà")
        try:
            record_scores(state, metrics, score(output, state, epoch, pack))
        except (OSError, subprocess.CalledProcessError, ValueError, KeyError, TypeError) as error:
            metrics["evaluation"] = "Failed"
            print(f"Softcatalà epoch {epoch} failed: {error}", file=sys.stderr)
    if midpoint:
        phase = f"Training epoch {math.ceil(epoch)} · second half"
        if metrics["evaluation"] == "Failed":
            phase += " · midpoint evaluation failed"
    elif state["epochs"] is None:
        if metrics["evaluation"] != "Complete":
            state["stop"] = True
            phase = "Evaluation failed"
        elif not complete_epoch(state, metrics):
            state["stop"] = True
            phase = "Incomplete data coverage"
        else:
            phase = "Finalizing" if state.get("stop") else f"Training epoch {epoch + 1}"
    else:
        phase = f"Training epoch {epoch + 1} of {state['epochs']}" if epoch < state["epochs"] else "Finalizing"
    save(output, state, phase)


def render(state):
    history = state["history"]
    completed = sum(complete_epoch(state, row) for row in history)
    active = state["phase"].startswith(("Preparing", "Training epoch", "Exporting", "Evaluating", "Finalizing"))
    refresh = '<meta http-equiv="refresh" content="30">' if active else ""
    training = []
    evaluation = []
    for row in sorted(history + state.get("midpoints", []), key=lambda r: r["epoch"], reverse=True):
        epoch = row["epoch"]
        wer = f"{row['mean_wer']:.3%}" if "mean_wer" in row else "—"
        if row["step"] in state.get("fleurs_pending", []):
            wer += " (legacy FLEURS)"
        pack = f'<a href="{escape(row["pack"])}">INT4</a>' if row.get("pack") else "—"
        training.append(f"""<tr><th>{epoch}</th>
<td><a href="experiment/epoch-{epoch}.pt">PT</a> · {pack}</td>
<td>{row['step']:,}</td><td>{row.get('clips', '—')}</td><td>{row['train_loss']:.4f}</td><td>{row['dev_loss']:.4f}</td>
<td>{wer}</td><td>{row['lr']:.3g}</td><td>{row['seconds']:.1f} s</td>
<td>{row['audio_seconds']/3600:.2f} h</td><td>{row['audio_seconds']/row['seconds']:.1f}×</td></tr>""")
        if "scores" not in row:
            label = row["evaluation"]
            if label == "Failed":
                label = f'<a href="eval/epoch-{epoch}/eval.log">Failed · view log</a>'
            evaluation.append(f'<tr><th>{epoch}</th><td colspan="7">{label}</td></tr>')
            continue
        for mode in MODES:
            cells = []
            for key, _, _ in BENCHMARKS.values():
                score_row = row["scores"][mode][key]
                cells.append(f"<td>{score_row['n']:,}</td>")
                cells.extend(f"<td>{score_row[m]:.2%}</td>" for m in ("wer", "cer"))
            evaluation.append(f"""<tr><th>{epoch}</th><td>
<a href="eval/epoch-{epoch}/tinyasr-ca-{mode}.json">{mode.capitalize()}</a></td>{''.join(cells)}</tr>""")

    datasets = []
    splits = state.get("datasets") or {"cv_train": state["train"]}
    for split, stats in (splits | {"cv_dev": state["dev"]}).items():
        label = {"cv_train": "Common Voice · train", "cv_dev": "Common Voice · validation"}.get(
            split, "ParlamentParla v3 · " + escape(split))
        speakers = format(stats["speakers"], ",") if "speakers" in stats else "—"
        datasets.append(f"""<tr><th>{label}</th><td>{stats['clips']:,}</td>
<td>{speakers}</td><td>{stats['hours']:.3f} h</td></tr>""")
    schedule = f"{state['steps']:,} steps per epoch" if state["steps"] else "One full training pass per epoch"
    if state["epochs"] is None:
        progress = f"{completed} full epoch{'s' if completed != 1 else ''} completed"
        detail = "Evaluate halfway and at epoch end. Stop on the first full epoch that ties or increases mean WER across both datasets and modes."
        if "best_epoch" in state:
            best = state["best_epoch"]
            detail += (f' Best mean WER {state["best_wer"]:.3%} at '
                       f'<a href="experiment/epoch-{best}.pt">epoch {best}</a>.')
    else:
        progress = f"{completed} / {state['epochs']} epochs"
        detail = f'<progress value="{completed}" max="{state["epochs"]}"></progress>'
    if state.get("fleurs_pending"):
        detail += (f' <strong>FLEURS correction in progress. {len(state["fleurs_pending"])} '
                   'checkpoints pending. Exclude legacy scores from comparisons.</strong>')
    if state.get("legacy_lr_log"):
        detail += (' Original batch logs show the unscaled schedule. '
                   '<a href="optimizer_lr.csv">Recorded optimizer rates</a> include the multiplier.')
    if state.get("quick_checks"):
        detail += ' <a href="quick/index.html">Quick WER checks</a> after 30 minutes and every two hours.'
    if "encoder_scale" in state:
        detail += (f' Spanish RNN-T weights adapted to Catalan. Encoder learning rate set to zero for '
                   f'{state["freeze_steps"]} steps, then trained at {state["encoder_scale"]:.0%} '
                   f'of the head rate. Learning rate multiplier {state["lr_scale"]}.')
    if "resumed" in state:
        resume = state["resumed"]
        detail += (f' Resumed epoch {resume["epoch"]} at step {resume["step"]:,}.'
                   ' Its subsequent training loss covers batches since recovery.')
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">{refresh}
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Catalan TinyASR · Training status</title>
<style>
body{{margin:0;background:#f4f7fa;color:#152c41;font:16px/1.5 system-ui,sans-serif}}
main{{max-width:1060px;margin:auto;padding:4vw}}h1,h2{{line-height:1.2;margin:0 0 .6em}}
h2{{font-size:1.2rem;margin-top:1.8em}}p{{margin:.5em 0;color:#455b70}}
header{{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline}}
strong,a{{color:#006c67}}small{{color:#526477}}div{{overflow:auto;border:1px solid #dce4ec;border-radius:10px}}
table{{border-collapse:collapse;width:100%;background:white;font-variant-numeric:tabular-nums}}
th,td{{text-align:right;white-space:nowrap;padding:.65em .9em;border-bottom:1px solid #e6ecf1}}
th:first-child,td[colspan]{{text-align:left}}thead{{background:#e5edf5;font-size:.9em}}
progress{{accent-color:#007a74;width:100%}}a{{text-underline-offset:3px}}
</style></head><body><main>
<header><h1>Catalan TinyASR</h1><small>Updated {state['updated']}</small></header>
<header><strong>{escape(state['phase'])}</strong><span>{progress}</span></header>
<p>{detail}</p>
{timed_table(state)}
<h2>Training</h2>
<div><table><thead><tr><th>Epoch</th><th>Files</th><th>Step</th><th>Clips</th><th>Train loss</th><th>Dev loss</th>
<th>Mean WER</th><th title="Highest optimizer group rate at this step">Applied LR</th><th>Time</th><th>Audio</th><th>Speed</th></tr></thead>
<tbody>{''.join(training) or '<tr><td colspan="11">Waiting for the first checkpoint</td></tr>'}</tbody></table></div>
<h2>Softcatalà · INT4</h2>
<div><table><thead><tr><th rowspan="2">Epoch</th><th rowspan="2">Mode</th>
<th colspan="3">FLEURS</th><th colspan="3">OpenSLR-69</th></tr>
<tr><th>Clips</th><th>WER</th><th>CER</th><th>Clips</th><th>WER</th><th>CER</th></tr></thead>
<tbody>{''.join(evaluation) or '<tr><td colspan="8">Awaiting epoch results</td></tr>'}</tbody></table></div>
<h2>Catalan datasets</h2>
<div><table><thead><tr><th>Prepared split</th><th>Clips</th><th>Speakers</th><th>Audio</th></tr></thead>
<tbody>{''.join(datasets)}</tbody></table></div>
<h2>Run settings</h2>
<p>Zipformer RNN-T · en-es-it-pt encoder · {escape(state['precision'].upper())} · GPU {escape(state['gpu'])}
· {state['vocab_size']:,} tokens · trainer seed {state['seed']} · sampler seed {state.get('sampler_seed', 0)}</p>
<p>{schedule} · {state['max_duration']} s per batch per GPU ·
{state['cooldown']:,} cooldown steps · <a href="recipe.json">Recipe</a></p>
</main></body></html>"""




def quick_check(output, checkpoint):
    # Isolate the exporter so the main run's latest pack and scores never change.
    state = load(output)
    state["eval"]["datasets"] = str(output / "benchmarks")
    root = output / "quick"
    experiment = root / "experiment"
    experiment.mkdir(parents=True, exist_ok=True)
    if not (root / "tokenizer").exists():
        (root / "tokenizer").symlink_to(output / "tokenizer")
    step = int(checkpoint.stem.split("-")[1])
    target = experiment / f"epoch-{step}.pt"
    if not target.exists():
        os.link(checkpoint, target)
    pack = export(root, state, step)
    rows = score(root, state, step, pack, quick=True)["full-context"]
    rates = [rows[key]["wer"] for key in ("fleurs_ca", "openslr69_ca")]
    warning = "ALERT" if min(rates) >= 0.95 else "OK"
    return f"Step {step:,} · FLEURS {rates[0]:.2%} · OpenSLR {rates[1]:.2%} · {warning}"


def start_checks(output):
    import threading
    import time

    root = output / "quick"
    root.mkdir(exist_ok=True)

    def publish(message):
        line = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC") + " · " + message
        print(line, flush=True)
        with (root / "index.html").open("a") as page:
            if not page.tell():
                page.write('<meta charset="utf-8"><meta http-equiv="refresh" content="60">'
                           '<h2>Full-context WER · 12 clips per dataset</h2>')
            page.write(f"<p>{escape(line)}</p>\n")

    def watch():
        due = time.monotonic() + 1800
        while True:
            time.sleep(max(0, due - time.monotonic()))
            try:
                # Avoid the brief window while torch.save is writing a file.
                files = [p for p in (output / "experiment").glob("checkpoint-*.pt")
                         if time.time() - p.stat().st_mtime > 30]
                if not files or not load(output)["phase"].startswith("Training epoch"):
                    time.sleep(60)
                    continue
                latest = max(files, key=lambda p: int(p.stem.split("-")[1]))
                publish(quick_check(output, latest))
            except Exception as error:
                publish(f"Quick evaluation failed · {error}")
                time.sleep(300)
                continue
            due = max(due + 7200, time.monotonic() + 60)

    publish("Checks started. First check in 30 minutes. Alerts do not stop training.")
    threading.Thread(target=watch, daemon=True).start()


def timed_table(state):
    if not state.get("timed_start"):
        return ""
    rows = []
    for job in reversed(state.get("timed", [])):
        step = job["step"]
        path = f"timed/experiment/epoch-{step}"
        pack = f' · <a href="{path}.tzf.gz">INT4</a>' if job.get("pack") else ""
        if step in state.get("fleurs_pending", []):
            pack += " · legacy FLEURS"
        cells = []
        for mode, scores in job.get("scores", {}).items():
            href = f"timed/eval/epoch-{step}/tinyasr-ca-{mode}.json"
            for key, _, _ in BENCHMARKS.values():
                cells.append(f'<td><a href="{href}">{scores[key]["wer"]:.2%}</a></td>')
        if cells:
            cells.append(f'<td>{job["mean_wer"]:.2%}</td>')
        else:
            cells.append(f'<td colspan="5">{escape(job["evaluation"])}</td>')
        rows.append(f'<tr><th>{job["utc"]}</th><td><a href="{path}.pt">{step:,}</a>{pack}</td>'
                    + ''.join(cells) + '</tr>')
    return """<h2>Two-hour checkpoints · CPU evaluation</h2>
<p>400 clips per dataset. Select a step to download its checkpoint or a WER to see the results.</p>
<div><table><thead><tr><th>Saved UTC</th><th>Step</th><th>FLEURS stream</th><th>OpenSLR stream</th>
<th>FLEURS full</th><th>OpenSLR full</th><th>Mean WER</th></tr></thead>
<tbody>""" + (''.join(rows) or '<tr><td colspan="7">Waiting for first two-hour checkpoint</td></tr>') + '</tbody></table></div>'


def queue_checkpoint(output, state, now):
    root = output / "timed"
    jobs = state.get("timed", [])
    if now < state["timed_start"] + 7200 * (len(jobs) + 1):
        return None
    files = [p for p in (output / "experiment").glob("checkpoint-*.pt")
             if now - p.stat().st_mtime > 30]
    if not files:
        return None
    latest = max(files, key=lambda p: int(p.stem.split("-")[1]))
    step = int(latest.stem.split("-")[1])
    if jobs and step <= jobs[-1]["step"]:
        return None
    target = root / f"experiment/epoch-{step}.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        os.link(latest, target)
    if not (root / "tokenizer").exists():
        (root / "tokenizer").symlink_to(output / "tokenizer")
    stamp = datetime.fromtimestamp(target.stat().st_mtime, timezone.utc)
    return dict(step=step, utc=stamp.strftime("%Y-%m-%d %H:%M"), evaluation="Queued")


def update_job(output, job, midpoint=False):
    import fcntl
    with (output / ".status.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = load(output)
        rows = state.setdefault("midpoints" if midpoint else "timed", [])
        for i, row in enumerate(rows):
            if row["step"] == job["step"]:
                rows[i] = job
                break
        else:
            rows.append(job)
        save(output, state, state["phase"])


def run_job(output, job, midpoint=False):
    import traceback
    root = output if midpoint else output / "timed"
    state = load(output)
    key = job["epoch"] if midpoint else job["step"]
    try:
        job["evaluation"] = "Evaluating"
        if midpoint:
            pack = output / job["pack"]
        else:
            pack = export(root, state, key)
            job["pack"] = str(pack.relative_to(output))
        update_job(output, job, midpoint)
        scores = score(root, state, key, pack)
        # A timed checkpoint must never participate in full-epoch stopping.
        record_scores(dict(epochs=1), job, scores)
    except Exception:
        traceback.print_exc()
        job["evaluation"] = "Failed"
    update_job(output, job, midpoint)


def timed_worker(output):
    import fcntl
    import time
    from concurrent.futures import ThreadPoolExecutor

    with (output / ".worker.lock").open("a") as lock, ThreadPoolExecutor(max_workers=1) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        future = None
        while True:
            state = load(output)
            if state.get("stop") or state["phase"].startswith(("Stopped", "Training interrupted")):
                return
            if state["phase"].startswith("Training epoch"):
                job = queue_checkpoint(output, state, time.time())
                if job:
                    update_job(output, job)
                    state = load(output)
            if future is None or future.done():
                if future:
                    future.result()
                pending = [(row, True) for row in state.get("midpoints", []) if row.get("pack")
                           and row["evaluation"] in ("Queued", "Evaluating")]
                pending += [(row, False) for row in state.get("timed", [])
                            if row["evaluation"] in ("Queued", "Evaluating")]
                future = pool.submit(run_job, output, *pending[0]) if pending else None
            time.sleep(30)


def start_timed_worker(output):
    import threading
    threading.Thread(target=timed_worker, args=(output,), daemon=True).start()


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        timed_worker(Path(sys.argv[2]).resolve())
    else:
        import fcntl
        directory = Path(sys.argv[1])
        with (directory / ".status.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            finish_epoch(directory, json.loads(sys.argv[2]))
