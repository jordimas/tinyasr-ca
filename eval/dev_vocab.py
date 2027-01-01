"""Count normalized training words to identify recognition errors on rare words."""
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, "/opt/softcatala/asr")
from asr_eval_common import normalize_text

counts = Counter()
with Path(sys.argv[1]).open() as text:
    for line in text:
        counts.update(normalize_text(line).split())
Path(sys.argv[2]).write_text(json.dumps(counts, ensure_ascii=False))
