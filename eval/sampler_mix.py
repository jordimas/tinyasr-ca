"""Replay the single-GPU Catalan sampler to measure data mix without loading audio."""
from collections import Counter
import json
from pathlib import Path
import sys

from lhotse import CutSet
from lhotse.dataset import DynamicBucketingSampler

run = Path(sys.argv[1])
epoch = int(sys.argv[2])
state = json.loads((run / "training_status.json").read_text())
sampler = DynamicBucketingSampler(CutSet.from_jsonl_lazy(run / "train.cuts.jsonl.gz"),
    max_duration=state["max_duration"], shuffle=True, num_buckets=30, buffer_size=150000,
    drop_last=False)
sampler.seed = state["sampler_seed"]
sampler.set_epoch(epoch - 1)
total = Counter()
counts = Counter()
seconds = Counter()
start = 1


def emit(step):
    print(json.dumps(dict(start=start, end=step, clips=dict(counts), seconds=dict(seconds),
                          cumulative=sum(total.values()))), flush=True)
    counts.clear()
    seconds.clear()


for step, cuts in enumerate(sampler, 1):
    for cut in cuts:
        split = cut.id.split("-")[0]
        counts[split] += 1
        total[split] += 1
        seconds[split] += cut.duration
    if step % 500 == 0 or step == 52509:
        emit(step)
        start = step + 1
if counts:
    emit(step)
assert dict(total) == {k: v["clips"] for k, v in state["datasets"].items()}
if len(state["history"]) >= epoch:
    observed = state["history"][epoch-1]["step"]
    previous = state["history"][epoch-2]["step"] if epoch > 1 else 0
    assert step == observed - previous
