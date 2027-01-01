#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
work=${PILOT_WORK:-/tmp/tinyasr-ca-$UID}
mkdir -p "$work" runs
options=(--rm --user "$(id -u):$(id -g)" --shm-size 8g
         -v "$PWD/train.py:/src/train.py:ro" -v "$PWD/pilot.py:/src/pilot.py:ro"
         -v "$PWD/resume.py:/src/resume.py:ro"
         -v "$PWD/adapt.py:/src/adapt.py:ro"
         -v "$PWD/parlament.py:/src/parlament.py:ro"
         -v "$PWD/training_status.py:/src/training_status.py:ro" -v "$PWD/eval:/src/eval:ro"
         -v "$work:/job" -v "$PWD/runs:/job/runs" -e XDG_CACHE_HOME=/tmp/cache)
case "${1:-}" in
    fresh)
        [[ $# == 1 ]] || { echo "Usage: bash pilot.sh fresh" >&2; exit 2; }
        : "${PILOT_WORK:?Set PILOT_WORK to a separate persistent data directory}"
        : "${MDC_API_KEY:?Export your Mozilla Data Collective API key}"
        if [[ $work != /* || -e "$work/full" || -e "$work/ca-v2" ]]; then
            echo "Choose an absolute PILOT_WORK without a full or ca-v2 directory." >&2
            exit 1
        fi
        docker build -t tinyasr-ca:pilot .
        bash pilot.sh verify
        bash pilot.sh prepare
        bash pilot.sh train --index-only --output full
        exec bash pilot.sh adapt --output ca-v2
        ;;
    prepare-fleurs)
        exec docker run "${options[@]}" -e PYTHONPATH=/opt/prepare tinyasr-ca:pilot \
            python /opt/softcatala/asr/dataset_preparation.py --output-dir benchmarks-42d0c54/fleurs_ca_test_400
        ;;
    apply_fleurs|rescore_fleurs)
        script=$1
        shift
        exec docker run "${options[@]}" --network none tinyasr-ca:pilot python -u "/src/eval/$script.py" "$@"
        ;;
    publish)
        shift
        mkdir -p public
        exec docker run "${options[@]}" -v "$PWD/publish.py:/src/publish.py:ro" -v "$PWD/README.md:/src/README.md:ro" \
            -v "$PWD/public:/src/public" -e HF_TOKEN -e HF_HUB_DISABLE_XET=1 \
            tinyasr-ca:pilot python -u /src/publish.py "$@"
        ;;
    adapt)
        shift
        docker run "${options[@]}" tinyasr-ca:pilot python /src/adapt.py --prepare
        exec docker run "${options[@]}" --gpus device=0 --network none \
            -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True tinyasr-ca:pilot python /src/adapt.py "$@"
        ;;
    resume)
        shift
        exec docker run "${options[@]}" --gpus device=0 --network none \
            -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True tinyasr-ca:pilot python /src/resume.py "$@"
        ;;
    prepare-eval) ;;
    prepare|prepare-check)
        options+=(-e MDC_API_KEY)
        ;;
    verify|benchmark|check|train)
        if [[ $1 != verify && " $* " != *" --skip-eval "* && " $* " != *" --help "* ]]; then
            eval_args=()
            if [[ $1 == check ]]; then
                eval_args+=(--check)
            fi
            docker run "${options[@]}" tinyasr-ca:pilot python /src/pilot.py prepare-eval "${eval_args[@]}"
        fi
        options+=(--gpus device=0 --network none)
        if [[ $1 == check || $1 == train ]]; then
            action=$1
            shift
            if [[ $action == check ]]; then
                set -- --parlament parlament-check --train-clips 226 --dev-clips 26 --epochs 2 \
                    --cooldown 2 --datasets benchmarks-check --output runs/check "$@"
            fi
            exec docker run "${options[@]}" tinyasr-ca:pilot python /src/train.py \
                --upstream /opt/upstream --icefall-root /opt/icefall --common-voice ca \
                --precision fp16 "$@"
        fi
        ;;
    *)
        echo "Usage: bash pilot.sh {fresh|prepare-fleurs|apply_fleurs|rescore_fleurs|prepare|prepare-check|verify|check|train|publish|adapt|resume|benchmark} [options]" >&2
        exit 2
        ;;
esac
exec docker run "${options[@]}" tinyasr-ca:pilot python /src/pilot.py "$@"
