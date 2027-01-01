#!/usr/bin/env bash
# From /job inside the pilot container, after adapt --pilot.
set -euo pipefail
run=${1:-pilot-v2}
datasets="$run/benchmarks"
suffix=""
if [[ ${2:-} == --full ]]; then
    datasets=${EVAL_DATASETS:-benchmarks}
    suffix=-400
fi
python /src/eval/export_initial.py "$run"
for kind in stock initial; do
    model=donor/models/en-es-it-pt.tzf.gz
    lang=es
    if [[ $kind == initial ]]; then
        model="$run/initial.tzf"
        lang=ca
    fi
    python /src/eval/evaluate.py --harness /opt/softcatala/asr --library /opt/libtinyasr.so \
        --model "$model" --language "$lang" --vad /opt/upstream/models/silero_vad.onnx.gz \
        --datasets "$datasets" --output "$run/$kind$suffix"
done
python /src/eval/compare_baseline.py "$run" "${2:-}"
