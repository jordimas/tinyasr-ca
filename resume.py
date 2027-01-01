"""Continue a single-GPU full pass from a rolling step checkpoint."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import training_status as status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("step", type=int)
    parser.add_argument("--previous-seconds", type=float, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    state = status.load(output)
    experiment = output / "experiment"
    if state["epochs"] is not None or state["steps"] or state["gpu"] != "0":
        parser.error("Requires a single-GPU early-stop run")
    if not (experiment / f"checkpoint-{args.step}.pt").is_file():
        parser.error("Missing step checkpoint")
    launch = json.loads((experiment / "launch.json").read_text())
    command = launch["command"]
    command[command.index("--start-batch") + 1] = str(args.step)
    previous = state["history"][-1]["step"] if state["history"] else 0
    if args.step <= previous:
        parser.error("Checkpoint must follow the last completed epoch")
    clips = sum(r["clips"] for r in state["datasets"].values())
    seconds = sum(r["hours"] for r in state["datasets"].values()) * 3600
    support = Path(state["upstream"]) / "train/support"
    env = os.environ | launch["environment"] | {
        "CUDA_VISIBLE_DEVICES": "0", "TRAINING_ROOT": str(support),
        "PYTHONPATH": f"/opt/icefall:{support}:{support}/tdt",
        "LHOTSE_DUR_TOL": "30.0", "NCCL_NVLS_ENABLE": "0",
        "TINYASR_STATUS": str(Path(status.__file__).resolve()),
        "TINYASR_EPOCHS": "1", "TINYASR_EARLY_STOP": "1",
        "TINYASR_PASS_SECONDS": str(seconds), "TINYASR_HALF_CLIPS": str((clips + 1) // 2),
        "TINYASR_EPOCH_OFFSET": str(args.step - previous),
        "TINYASR_PREVIOUS_SECONDS": str(args.previous_seconds),
    }
    epoch = len(state["history"]) + 1
    state["resumed"] = {"epoch": epoch, "step": args.step}
    status.save(output, state, f"Training epoch {epoch} · resumed from step {args.step}")
    if state.get("quick_checks"):
        status.start_checks(output)
    if state.get("timed_start"):
        status.start_timed_worker(output)
    try:
        subprocess.run(command, cwd=support.parent, env=env, check=True)
        state = status.load(output)
        if not state.get("stop") or any(r["clips"] != clips or r["evaluation"] != "Complete"
                                        for r in state["history"]):
            raise RuntimeError("Check training coverage and Softcatalà evaluation")
    except BaseException:
        status.save(output, status.load(output), "Training interrupted")
        raise
    status.save(output, state, f"Stopped at epoch {len(state['history'])} · mean WER did not improve")


if __name__ == "__main__":
    main()
