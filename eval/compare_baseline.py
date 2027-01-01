"""Compare the same Catalan evaluation sets before and after adaptation."""
import json
from pathlib import Path
from statistics import mean
import sys

run = Path(sys.argv[1])
full = "--full" in sys.argv
n = 400 if full else 12
suffix = "-400" if full else ""
models = [
    ("Stock (es)", "stock" + suffix, "es"),
    ("Zero steps (ca)", "initial" + suffix, "ca"),
]
if not full:
    models.extend([("Pilot midpoint", "eval/epoch-0.5", "ca"), ("Pilot end", "eval/epoch-1", "ca")])
print(f"WER on {n} clips per dataset. Mean gives each dataset and mode equal weight.\n")
print("| Model | FLEURS streaming | OpenSLR streaming | FLEURS full | OpenSLR full | Mean |")
print("|---|---:|---:|---:|---:|---:|")
for label, folder, lang in models:
    values = []
    for mode in ("streaming", "full-context"):
        path = run / folder / f"tinyasr-{lang}-{mode}.json"
        rows = json.loads(path.read_text())["benchmarks"]
        for name in ("fleurs_ca", "openslr69_ca"):
            row = rows[name]
            if row["n"] != n or row.get("num_errors") or not 0 <= row["wer"] < float("inf"):
                raise ValueError(f"Incomplete results in {path} for {name}")
            values.append(row["wer"])
    print("|", label, "|", " | ".join(f"{v:.2%}" for v in values + [mean(values)]), "|")
