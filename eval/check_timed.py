"""Run the real CPU checkpoint path on the transfer pilot, in an isolated folder."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import training_status as status

pilot = Path(sys.argv[1]).resolve()
with TemporaryDirectory(dir=pilot) as tmp:
    output = Path(tmp)
    state = status.load(pilot)
    state.update(timed_start=time.time() - 7201, history=[], midpoints=[])
    status.save(output, state, "Training epoch 1")
    (output / "tokenizer").symlink_to(pilot / "tokenizer")
    (output / "experiment").mkdir()
    checkpoint = output / "experiment/checkpoint-300.pt"
    os.link(pilot / "experiment/checkpoint-300.pt", checkpoint)
    job = status.queue_checkpoint(output, state, time.time() + 31)
    checkpoint.unlink()
    status.update_job(output, job)
    status.run_job(output, job)
    result = status.load(output)
    assert result["timed"][0]["evaluation"] == "Complete"
    assert not result.get("stop") and not result["history"]
    assert f"{job['mean_wer']:.2%}" in (output / "training_status.html").read_text()
    print(f"Verified background scoring at step 300 · mean WER {job['mean_wer']:.2%}")
