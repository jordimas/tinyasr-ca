# Catalan ASR evaluation

Run from a Softcatalà `ai-eval-catalan/asr` checkout with its `uv` environment. Build the TinyASR C API shared library from the runtime repository.

```bash
project="$PWD"  # Start in the tinyasr-ca checkout
cd /path/to/tinyasr
cargo rustc --manifest-path /path/to/tinyasr/Cargo.toml --release --features c-api --lib --crate-type cdylib
cd /path/to/ai-eval-catalan/asr
uv run python "$project/eval/evaluate.py" \
  --harness . --library /path/to/tinyasr/target/release/libtinyasr.so \
  --model /path/to/run/ca.tzf.gz --vad /path/to/silero_vad.onnx.gz \
  --prepare --output "$project/eval/results"
```

The script uses Softcatalà’s preparation scripts, standard Catalan FLEURS and OpenSLR-69 manifests (400 clips each), and original WER/CER scorer. It writes one JSON file per runtime mode. Streaming scores use the live session’s final committed text, including any built-in rescoring.

[Softcatalà ASR harness](https://github.com/Softcatala/ai-eval-catalan/tree/main/asr) · [TinyASR runtime](https://github.com/dkaraush/tinyasr)

## Check the original training checkpoint

Inside the pilot container, run these commands from `/job` with the original run directory and checkpoint. They bypass the pack exporter, runtime, VAD and Softcatalà harness.

```bash
python /src/eval/check_checkpoint.py full full/experiment/epoch-0.5.pt --samples 6 --chunk 16
python /src/eval/check_checkpoint.py full full/experiment/epoch-0.5.pt --samples 6 --chunk -1
python /src/eval/check_checkpoint.py full full/experiment/epoch-0.5.pt --pairs 32
```

The first two commands use a small modified beam search for diagnosis. The third compares transducer losses for correct and swapped transcripts on equal-length Common Voice dev pairs, then compares the trained and original encoders on those pairs. Similar loss after swapping suggests the model is ignoring speech content. These checks do not replace the official WER evaluation.

## Untuned WER

Inside the pilot container from `/job`, run `bash /src/eval/baseline.sh pilot-v2` after the transfer pilot. Add `--full` for 400 clips per dataset. The original pack uses Spanish decoding on Catalan audio. The Catalan baseline exports the exact initialization before any optimizer steps. Run `python /src/eval/compare_baseline.py pilot-v2` with the same optional flag to reprint the table.

For a partial streaming FLEURS score, run `OMP_NUM_THREADS=1 python /src/eval/partial_wer.py ca-v2/timed/experiment/epoch-12500.tzf.gz 207` from `/job`. This decodes the first 207 clips again with the same runtime and Softcatalà normalization, then calculates WER over the combined transcripts.

## Compare saved checkpoints on development speech

Inside the pilot image from `/job`, use the two retained steps you want to compare. The second step is also scored at beam width 8. Only the Common Voice development split is decoded. The training transcripts supply word frequencies.

```bash
mkdir -p ca-v2/analysis
python /src/eval/dev_vocab.py full/transcripts.txt ca-v2/analysis/counts.json
OMP_NUM_THREADS=1 python /src/eval/dev_decode.py ca-v2 12500 25500
python /src/eval/dev_errors.py ca-v2/analysis/dev-12500-25500.jsonl >ca-v2/analysis/dev-12500-25500.md
```

To inspect the end of epoch 1, use `python /src/eval/sampler_mix.py ca-v2 1 >ca-v2/analysis/sampler-1.jsonl`. This replays the single-GPU sampler and verifies clip totals. To compare a timed step against a completed epoch, run `python /src/eval/dev_decode.py ca-v2 99000 112421 --final-epoch 1` and use the matching filename with `dev_errors.py`.

## Correct older FLEURS evaluations

[Softcatalà #65](https://github.com/Softcatala/ai-eval-catalan/pull/65) gives each recording its own file. The legacy cache reused filenames across speakers reading the same sentence. Fresh runs use the fix automatically.

For an existing run, set `PILOT_WORK` to its original data directory. Run these commands from the checkout during training, between quick checks and away from an epoch boundary. Omit `--pilot pilot-v2` if you have no pilot. Only FLEURS is downloaded again.

```bash
docker build -t tinyasr-ca:pilot .
bash pilot.sh prepare-fleurs
bash pilot.sh apply_fleurs ca-v2 --activate --pilot pilot-v2
bash pilot.sh rescore_fleurs ca-v2 --group small --workers 1 --pilot pilot-v2
bash pilot.sh rescore_fleurs ca-v2 --group full --workers 3 --pilot pilot-v2
bash pilot.sh apply_fleurs ca-v2 --pilot pilot-v2
```

Activation verifies all 400 waveforms and redirects future evaluations. CPU rescoring reuses saved packs. Rerun an interrupted group to finish it. Run the last command with `--watch` in another terminal to merge results as they arrive. It preserves OpenSLR scores, updates the full-epoch stopping reference and excludes pending results from release selection. Original reports and JSON scores remain in `before-fleurs-42d0c54` and `rescore-42d0c54/previous` under the run directory. For subsequent full baselines set `EVAL_DATASETS=/job/benchmarks-42d0c54` inside the container.

For a cache prepared before the fix with no active run, move the old `fleurs_ca_test_400` directory outside `benchmarks` and rebuild the image. Run `bash pilot.sh prepare-eval` to regenerate missing evaluation files.
