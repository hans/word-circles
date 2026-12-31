# word-circles

Replication of Naowarat, Tang & Goldwater, *Deep Speech Representations Track Word Timing along a Low-Dimensional Circular Trajectory* (`docs/ref.pdf`) with HuBERT-base. The spec is [#16](https://github.com/hans/word-circles/issues/16).

## Running

```sh
uv sync
# full run (prod, one GPU)
uv run snakemake -j4 --resources gpu=1
# local smoke run (CPU, ~300 utterances per split, plumbing only)
uv run snakemake -j4 --resources gpu=1 --configfile config.smoke.yaml
uv run pytest
```

Rules call `python` directly; never run several `uv run` commands at once, because they deadlock on uv's lock.

`HF_HOME`, `XDG_CACHE_HOME` (Snakemake) and `MPLCONFIGDIR` must point at writable directories. Without it, `transformers` and Snakemake fail when the default caches under `$HOME` are read-only.

## Graded RoSeg confidence on TIMIT

`outputs/graded-wav2vec2-base-960h-peak99/train-tuned/timit/roseg_{cpca,leace}_frame_graded_scores.parquet` holds per-frame RoSeg boundary confidence for the 499 TIMIT sentences scored by [abstractography](https://github.com/ruca-boka/abstractography). The confidence is minus the smoothed angle to the first frame, for every layer of causal wav2vec2-base-960h. The subspaces are fit on the 10 h train sample's word alignments from the HF dataset, and each layer's W is tuned on the same sample (see the next section). The files use the schema of abstractography's `rsa_wbc_frame_graded_scores.parquet`. Design: `docs/superpowers/plans/2026-10-22-roseg-graded-timit.md` and `docs/superpowers/plans/2026-12-16-hf-annotations.md`.

These targets need the HF `timit-no_repeats` dataset at `data/timit-no_repeats`, since TIMIT is not fetched. The causal features go to memory-mapped `features.h5` caches under `w2v2.cache_dir` (default `/scratch/jgauthier/word-circles`, about 72 GB for the train sample). To follow extraction progress, run `tail -f outputs/w2v2-wav2vec2-base-960h-peak99/logs/extract_train.log`. To check our features against abstractography's own `.npz` files, set `w2v2.reference_npz_dir`. The extraction peak-normalises every utterance to 0.99 of full scale, like abstractography's TIMIT WAVs (`w2v2.peak_normalise`; `null` keeps native amplitude). Caches go to `wav2vec2-base-960h-causal-peak99/` and outputs to `outputs/w2v2-wav2vec2-base-960h-peak99/` and `outputs/graded-wav2vec2-base-960h-peak99/`; every model's outputs carry its name the same way. To score the self-supervised wav2vec2-base (no ASR fine-tuning) instead, overlay `config.w2v2-base.yaml`: `snakemake --configfile config.yaml config.w2v2-base.yaml -- outputs/graded-wav2vec2-base-peak99/train-tuned/timit/roseg_{cpca,leace}_frame_graded_scores.parquet` (the `--` keeps `--configfile` from swallowing the targets). Its caches go to `wav2vec2-base-causal-peak99/` and its outputs carry a `-wav2vec2-base` tag. `config.hubert-base.yaml` does the same for the self-supervised HuBERT base (`-hubert-base-ls960` tag). `config.hubert-base-ft100h.yaml` scores a community HuBERT base fine-tuned for ASR on train-clean-100 (`danieleV9H/hubert-base-libri-clean-ft100h-v3`, `-hubert-base-libri-clean-ft100h-v3` tag). `config.hubert-large.yaml` and `config.hubert-large-ft.yaml` score facebook's HuBERT large, self-supervised (`hubert-large-ll60k`) and fine-tuned for ASR on LibriSpeech 960 h (`hubert-large-ls960-ft`), over all 25 layers, tuning LEACE only (`w2v2.estimators`) on a trimmed 240-config grid; each cache is about 310 GB. These stable-layer-norm models take L0 as the first Transformer layer's input and, as in transformers 5's `hidden_states`, leave the encoder's final layer norm off L24. A standalone copy of the batched causal extractor (post-LN models only), with its equivalence test, is in `docs/causal-extraction/`.

## Tuned on train, scored on dev

`snakemake train_dev` tunes graded RoSeg and abstractography's dissimilarity, norm-trajectory and RSA measures on the 10 h train sample and scores them all on dev-clean with the pinned evaluator, at 20 ms and 50 ms (`train_dev.tolerances`). It writes `outputs/w2v2-<model>/train-dev/dev_scores.csv`, the graded curves under `outputs/graded-<model>/train-tuned/{devfull,timit}/`, and abstractography's cross-correlations in `train-dev/xcorr/`. The references are words TextGrids built from the HF datasets' alignments (`train_dev.datasets`). The abstractography measures run its own functions from a clone at `abstractography.dir`, reading the `features.h5` caches directly. Every job writes a progress bar to `train-dev/logs/`. Design: `docs/superpowers/plans/2026-12-15-train-tuned-dev-eval.md`.

Tests marked `data` need the fetched TextGrids (`uv run snakemake -j1 data/textgrids/dev`). The `gpu` test is a one-off CPU-vs-GPU parity check to run on prod.


The B3 phonotactic (phone 4-gram, Kneser-Ney) and B4 lexical (cohort) baselines (prior and posterior boundary probabilities) are `outputs/graded-baselines-timit/` from `snakemake outputs/graded-baselines-timit/summary.json`. `baselines_b3_tune` picks the discount on 10% of the training utterances held out, then `baselines_graded` refits on all of them, builds the B4 cohort from the same training words, and writes `{b3,b4}_{prior,posterior}_frame_graded_scores.parquet` (same columns as the RoSeg scores, with a single fixed `layer` of 0: the baselines use no model layer), `{b3,b4}_phones.parquet` and `summary.json`. The LM trains on `baselines.<corpus>.dataset` minus the eval stems. For LibriSpeech, add a stem function to `STEM_FUNCTIONS` in `src/word_circles/baselines.py` and a `baselines.librispeech` config entry.

`snakemake outputs/graded-baselines-timit/boundary_scores.csv` scores the baselines' prior, posterior and gap with the same pinned evaluator as the RoSeg tables (boundary P/R/F1, over-segmentation, R-value, token P/R/F1). A phone is a boundary where its score reaches a threshold (and, tuned too, is a local peak among neighbouring phones); threshold and peak are picked on dev R-value, then scored on dev and test (`word_circles.baseline_eval`, dev grids in `boundary_eval/`). TIMIT has no dev/test split, so its eval stems alternate between the two, with `words` references generated from the dataset's word times. A corpus with its own references takes `baselines.<corpus>.refs: {dev: ..., test: ...}` in the config, and needs `{b3,b4}_phones.parquet` covering both splits.
