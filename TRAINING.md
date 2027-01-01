# Training TinyASR Catalan

## Start a new run on a second machine

Use Linux x86-64, Docker with NVIDIA GPU support and a CUDA 12.4-compatible driver. Allow 350 GB for preparation plus space for Docker, temporary files and checkpoints. Accept the [Common Voice terms](https://mozilladatacollective.com/datasets/cmxnwzw8j00hr06mnps18sggt) and obtain a Mozilla Data Collective API key.

Run these commands in Bash on the second machine. Use a separate persistent disk directory for `PILOT_WORK`. Run inside `tmux` if connecting over SSH.

```bash
git clone https://github.com/jordimas/tinyasr-ca.git
cd tinyasr-ca
export PILOT_WORK="$HOME/tinyasr-data"
read -rsp 'Mozilla Data Collective API key: ' MDC_API_KEY
echo
export MDC_API_KEY
bash pilot.sh fresh
```

This builds the image, checks CUDA, downloads data, indexes the training splits and starts from the original Telegram weights on GPU 0. It never resumes another run or publishes a model. Open `$PILOT_WORK/ca-v2/training_status.html` to monitor it. The commands below are alternatives for testing and running individual stages.

## Offline example

Download the [INT4 pack](https://huggingface.co/softcatala/tinyasr-ca/tree/main/models) to `public/v1/models/ca.tzf.gz` or pass its path with `--pack`. With the Docker image below, `python transcribe.py recording.wav` uses `public/v1/models/ca.tzf.gz` on CPU. Omit the filename for the prepared FLEURS clip 1941 or pass `--pack` to select another local model.

## Training data and setup

Training uses [Common Voice Catalan 28](https://mozilladatacollective.com/datasets/cmxnwzw8j00hr06mnps18sggt) `train.tsv` and the clean/other, short/long training splits of [ParlamentParla v3](https://huggingface.co/datasets/projecte-aina/parlament_parla_v3) (BSC, Projecte Aina, CC BY 4.0). Common Voice dev is for validation. Softcatalà scores FLEURS and OpenSLR-69 in streaming and full-context modes.

The pinned ParlamentParla release has a truncated `clean_train_short_37.tar.gz`. Preparation retains all complete clips and verifies the 16,394 unavailable training IDs in `parlament/clean_train_short.missing.txt`. This gives 344,510 ParlamentParla and 1,227,429 Common Voice training clips.

The individual commands below default to `/tmp/tinyasr-ca-$UID` if `PILOT_WORK` is unset. The `fresh` command requires an explicit directory.

## End-to-end check

```bash
docker build -t tinyasr-ca:pilot .
bash pilot.sh verify
bash pilot.sh prepare-check
bash pilot.sh check
```

The check runs two epochs on 226 Common Voice and 16 ParlamentParla clips. It validates on 26 Common Voice clips and scores two clips per external dataset. Open `runs/check/training_status.html`. The optional `bash pilot.sh benchmark` times 1,000 steps on a larger sample.

## Catalan transfer pilot and full training

Run the following from a fresh work directory. Skip preparation and indexing if the manifests and tokenizer already exist under `$PILOT_WORK/full`.

```bash
bash pilot.sh prepare
bash pilot.sh train --index-only --output full
bash pilot.sh adapt --pilot --output pilot-v2
```

The pilot samples 4,800 training clips and evaluates 12 clips per Softcatalà dataset in both modes. Check `$PILOT_WORK/pilot-v2/training_status.html` and the [checkpoint diagnostics](eval/README.md) before launching a new run.

```bash
bash pilot.sh adapt --output ca-v2
```

Both runs reuse the original Spanish RNN-T weights and extend the tokenizer for Catalan. They use GPU 0, FP32 and a 100-second batch target. The encoder learning rate is zero for 100 steps and then uses 10% of the head learning rate. Full training starts fresh from the same initialization and uses all available training clips.

Open `$PILOT_WORK/ca-v2/training_status.html`. Every two hours a CPU worker retains the latest rolling checkpoint older than 30 seconds and scores 400 clips per dataset in both modes. Checkpoint age depends on the 500-step save interval. Midpoint scoring uses the same queue. Training waits only for the full-epoch scores. Full training stops on the first full epoch that ties or worsens mean WER across both datasets and modes. Keep about 2 GB per epoch plus 1 GB per two-hour checkpoint and 12 rolling step checkpoints. Each epoch and midpoint saves `experiment/epoch-N.pt`, `experiment/epoch-N.tzf.gz` and `eval/epoch-N/`. Two-hour results use `timed/` with step numbers.

A separate CPU check scores the latest rolling checkpoint on 12 clips per dataset in full-context mode 30 minutes after launch or resume and every two hours thereafter. See `quick/index.html`. WER of at least 95% on both sets raises an alert. Only full epochs control stopping. Budget about 1 GB per quick check for retained checkpoints.

Long recordings can spill saved activations to temporary files under `/job` after roughly 6 GiB of CPU offload. Leave at least 30 GB of temporary disk headroom.

After an interruption, use the run directory, last intact step and elapsed training seconds for the current epoch, e.g. `bash pilot.sh resume ca-v2 5000 --previous-seconds 3655`. Training loss restarts from the checkpoint.

## Publish a model

Run `bash pilot.sh publish ca-v2` to build the best fully evaluated checkpoint locally. Add `--step 99000` to pin a step. The Python script verifies that re-exporting the FP32 weights reproduces the evaluated INT4 bytes.

For authorized Softcatalà maintainers with a write token in `HF_TOKEN`, run `bash pilot.sh publish ca-v2 --publish`. This updates the same files on [Hugging Face](https://huggingface.co/softcatala/tinyasr-ca), verifies the downloads, and archives each distinct release under `public/v1/`, `public/v2/`, etc. The archive includes the Hub commit URL. Verify it with `(cd public/v1 && sha256sum -c SHA256SUMS)`.

## Sources

The Dockerfile pins the [TinyASR training code](https://huggingface.co/TelegramMessenger/TinyASR/tree/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/train), runtime, Icefall and Softcatalà evaluator. The local `tinyasr.patch` adapts the upstream training and export scripts for Catalan. See the [upstream license](licenses/TinyASR-Apache-2.0.txt).
