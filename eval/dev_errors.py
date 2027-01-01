"""Analyze paired full-context INT4 transcripts. Run in the pilot image."""
from collections import Counter
import json
from pathlib import Path
import sys
import unicodedata

import jiwer
import numpy as np


def strip_marks(word):
    return "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c))


def analyze(rows, name):
    ref = [r["ref"] for r in rows]
    hyp = [r["models"][name]["hyp"] for r in rows]
    result = jiwer.process_words(ref, hyp)
    durations = [r["models"][name]["seconds"] for r in rows]
    errors = []
    subs, deletions, insertions = Counter(), Counter(), Counter()
    for words, predicted, ops in zip(result.references, result.hypotheses, result.alignments):
        edits = 0
        for op in ops:
            a = words[op.ref_start_idx:op.ref_end_idx]
            b = predicted[op.hyp_start_idx:op.hyp_end_idx]
            if op.type == "substitute":
                subs.update(zip(a, b, strict=True))
            elif op.type == "delete":
                deletions.update(a)
            elif op.type == "insert":
                insertions.update(b)
            else:
                continue
            edits += max(len(a), len(b))
        errors.append(edits)
    assert sum(errors) == result.substitutions + result.insertions + result.deletions
    print(f"| {name} | {result.wer:.2%} | {jiwer.cer(ref, hyp):.2%} | {result.substitutions} | "
          f"{result.deletions} | {result.insertions} | {errors.count(0)} | {np.median(durations):.3f} s |")
    accents = sum(n for (a, b), n in subs.items() if strip_marks(a) == strip_marks(b))
    return dict(errors=np.array(errors), subs=subs, deleted=deletions, inserted=insertions,
                accents=accents, hyp=hyp, seconds=sum(durations))


def compare(a, b):
    change = metrics[b]["errors"] - metrics[a]["errors"]
    values = 100 * change[sample].sum(axis=1) / lengths[sample].sum(axis=1)
    lower, upper = np.quantile(values, [.025, .975])
    different = sum(x != y for x, y in zip(metrics[a]["hyp"], metrics[b]["hyp"]))
    print(f"\n**{a} → {b}** changed {different} normalized transcripts. "
          f"{sum(change < 0)} clips improved and {sum(change > 0)} worsened. "
          f"WER changed by {100 * sum(change) / sum(lengths):+.2f} percentage points "
          f"(95% paired clip bootstrap interval {lower:+.2f} to {upper:+.2f}). "
          f"Total decoding time changed by {metrics[b]['seconds'] / metrics[a]['seconds'] - 1:+.1%}.")


if __name__ == "__main__":
    source = Path(sys.argv[1])
    data = [json.loads(line) for line in source.read_text().splitlines()]
    rows = [r for r in data if r["ref"].strip()]
    lengths = np.array([len(r["ref"].split()) for r in rows])
    models = sorted(rows[0]["models"], key=lambda k: tuple(map(int, k.split("-b"))))
    old, current, wider = models
    print("# Common Voice Catalan development results\n")
    print(f"Full-context INT4 on {len(rows)} of {len(data)} clips with nonempty Softcatalà-normalized references, "
          f"{sum(lengths):,} words. Model labels give training step and beam width.\n")
    print("| Model | WER | CER | Substitutions | Deletions | Insertions | Exact clips | Median decode |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    metrics = {name: analyze(rows, name) for name in models}
    sample = np.random.default_rng(42).integers(len(rows), size=(5000, len(rows)))
    compare(old, current)
    compare(current, wider)
    print("\nIntervals resample clips, so they do not account for repeated speakers. "
          "Decoding order was randomized for each clip. Timings exclude loading and resampling and reflect shared CPU load.")
    cur = metrics[current]
    counts_file = source.parent / "counts.json"
    if counts_file.exists():
        counts = json.loads(counts_file.read_text())
        references = Counter(w for r in rows for w in r["ref"].split())
        print("\n## Reference errors by training frequency\n")
        print("Each rate counts substitutions and deletions per reference word in the group. "
              "Insertions have no corresponding reference word. Frequencies use the same normalization as scoring.\n")
        print("| Training occurrences | Reference words | Earlier errors | Later errors | Later rate |")
        print("|---|---:|---:|---:|---:|")
        for low, high, label in [(0, 0, "0"), (1, 9, "1–9"), (10, 99, "10–99"), (100, float("inf"), "100+")]:
            group = {w for w in references if low <= counts.get(w, 0) <= high}
            n = sum(references[w] for w in group)
            errors = [sum(v for (w, _), v in m["subs"].items() if w in group)
                      + sum(m["deleted"][w] for w in group) for m in (metrics[old], cur)]
            if n:
                print(f"| {label} | {n} | {errors[0]} | {errors[1]} | {errors[1]/n:.2%} |")
    print(f"\n## Recurring errors at {current}\n")
    print(f"Differences limited to diacritics account for {cur['accents']} substitutions.\n")
    print("Most frequent substitutions with counts\n")
    for (a, b), count in cur["subs"].most_common(10):
        print(f"- {a} → {b} ({count})")
    for key in ("deleted", "inserted"):
        print(f"\nMost often {key} words include " + ", ".join(
            f"{word} ({count})" for word, count in cur[key].most_common(8)) + ".")
    order = np.argsort(-cur["errors"], kind="stable")
    print(f"\nThe 25 clips with the most errors contribute {sum(cur['errors'][order[:25]])} "
          f"of {sum(cur['errors'])} word errors.")
    print("\n## Clips to review\n")
    for i in order[:10]:
        print(f"- {rows[i]['id']} · {cur['errors'][i]} errors · {rows[i]['ref']} → {cur['hyp'][i]}")
