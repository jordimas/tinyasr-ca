# Catalan TinyASR

1. Initialize from the float32 `en-es-it-pt` Zipformer encoder. Train a Catalan SentencePiece tokenizer that preserves accents, apostrophes, and `l·l`. Reinitialize vocabulary-dependent weights.
2. Check two small epochs, then train on the full Common Voice Catalan and ParlamentParla v3 training splits. Keep Softcatalà’s evaluation clips out of training. Use their mean WER for early stopping and checkpoint selection.
3. Export an INT4 `ca.tzf.gz`. Verify it in the stock runtime and run the [Softcatalà evaluation](eval/README.md) before scaling training.
4. **Obtain Jordi Mas’s explicit approval for each model release.** Ask and wait for approval before publishing any new version or overwriting the existing model on Hugging Face. Training, evaluation and local checkpoint exports can continue independently.

[TinyASR training recipes](https://huggingface.co/TelegramMessenger/TinyASR/blob/main/train/README.md) · [Common Voice Catalan](https://mozilladatacollective.com/datasets/cmxnwzw8j00hr06mnps18sggt)

## Catalan speech datasets beyond Common Voice

The active recipe uses Common Voice 28 train and all four ParlamentParla v3 training splits, including long recordings. The table below records earlier candidate estimates. For parliamentary speech, the estimates count only training clips under 30 seconds, following the cutoff in the [Gemma Catalan model card](https://huggingface.co/bloodbare/gemma-4-12B-it-ca).

| Dataset | Reported hours | Hours counted | License and selection |
| --- | ---: | ---: | --- |
| [ParlamentParla v3](https://huggingface.co/datasets/projecte-aina/parlament_parla_v3) | 1,006.56 train | 897.78 | CC BY 4.0. Both clean and other short training splits. |
| [Catalan YouTube Speech](https://huggingface.co/datasets/softcatala/catalan-youtube-speech) | 921.8 total | — | CC BY audio, MIT metadata and transcripts. Counted through the distilled subset below. |
| [Distilled Catalan YouTube Speech](https://huggingface.co/datasets/BSC-LT/distilled-catalan-youtube-speech) | 202.60 train | 202.60 | MIT dataset. Retain source audio attribution. Includes 131.8 hours of exact transcript matches and 70.8 hours of word-count matches. |
| [Corts Valencianes](https://huggingface.co/datasets/projecte-aina/corts_valencianes_asr_a) | 256.95 train | 227.12 | CC BY-NC 4.0. Valencian parliamentary speech for noncommercial use. |
| [3CatParla](https://www.isca-archive.org/iberspeech_2024/hernandezmena24_iberspeech.pdf) | 731.35 total | — | Manually transcribed TV broadcasts. Public access and dataset license remain unverified. |
| [PleIAs YouTube Commons](https://huggingface.co/datasets/PleIAs/audio_samples) | 979 Catalan audio | — | CC BY 3.0. Potential source only. Excluded from training and totals. PleIAs reports automatic transcripts without documenting Catalan coverage or human review. |
| **Potential additional hours including noncommercial data** | | **1,327.50** | |

Excluding Corts Valencianes leaves **1,100.38 hours**. Both estimates precede any length filtering of YouTube clips and checks for overlap with Common Voice and Softcatalà evaluation clips.

## Run the pilot

Follow the [Docker instructions](README.md) to prepare and check the mixed training data. The full training recipe streams all training cuts once per epoch. Common Voice development clips supply validation loss. Softcatalà evaluates exported models in both runtime modes.

## Training hardware

Start on the **L4 (24 GB)** with `--precision bf16`. Compare a **32 GB V100** with `--precision fp16` if available. Its roughly 3× higher memory bandwidth may help if the training run is bandwidth-limited. Favor the L4 over a 16 GB V100 for batch headroom. After warm-up, compare audio seconds processed per wall-clock second on the same data, using a batch size that fits each card.

[NVIDIA L4 specifications](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf#page=40) · [NVIDIA V100 specifications](https://images.nvidia.com/content/technologies/volta/pdf/volta-v100-datasheet.pdf)
