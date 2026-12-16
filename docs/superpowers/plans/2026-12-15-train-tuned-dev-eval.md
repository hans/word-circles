# Tune on train, evaluate on dev: graded RoSeg and abstractography's measures

Causal wav2vec2-base-960h (peak 0.99). Every method fits and tunes on the LibriSpeech 10 h train sample (2834
utterances, the existing `train` causal cache) and is scored on all of dev-clean (2703, the `devfull` cache). The
RoSeg replication is out of scope.

## Data

- Utterances: `{W2V2_OUT}/utts/train.txt`, `{W2V2_OUT}/utts/devfull.txt`.
- Alignments: the HF datasets (`data/librispeech-train-clean-100`, `data/librispeech-dev-clean`), for everything:
  - words TextGrids from `word_detail` for the pinned evaluator, named by LibriSpeech id like the caches;
  - phones (`word_phonemic_detail`) for RSA; word intervals (`word_detail`, silences dropped, `<unk>` kept) for
    abstractography's own tuning metric.
- Features: read straight from the `features.h5` caches through a lazy `(layers, frames, hidden)` view, so no `.npz`
  copies and no 72 GB in-memory load. Abstractography's functions only use `feats.shape`, `feats[layer]` and
  `feats[layer, a:b]`.

## Tuning on train (each method's native procedure)

- Graded RoSeg, per estimator (CPCA, LEACE) and layer: subspace as now (train). `graded tune-window` moves from the
  500-utterance dev sample to train with HF refs; same `w2v2.tune_grid`, same selection (best R-value with no
  empty utterance). One Snakemake job per (estimator, layer).
- Dissimilarity / norm trajectory, per layer: abstractography's `grid_search` loop (metrics x W x prominence,
  boundary F1 at tol 0.050 via `evaluate_corpus`, first strict max in grid order) on all of train. One job per
  (metric type, layer).
- RSA, per layer: abstractography's 5-fold CV over train (prototypes on 4/5, frame-level threshold extraction scored
  on 1/5, pooled F1 at tol 0.050) picks the layer, as `rsa_wbc.py` does; dev prototypes are then built on all of
  train. One job per layer.

## Evaluation on dev

For every method and layer, the train-selected config predicts boundaries on devfull, scored with the pinned s-malan
evaluator against the HF words TextGrids at 20 ms (`--tolerance 1` frame) and 50 ms (`--tolerance 0.05` s):
P/R/F1, OS, R-value, token P/R/F1, empty utterances. One table: `{W2V2_OUT}/train-dev/dev_scores.csv`.

Graded curves on devfull, one parquet per method in the `(stem, frame, graded_score, layer)` layout under
`{GRADED_OUT}/devfull/`:
- RoSeg: `graded_curve` at the train-tuned W;
- dissimilarity / norm trajectory: `smooth(compute_dissimilarity(...), W)` at each layer's train-tuned config
  (frame i = between frames i and i+1);
- RSA: per-frame `sim(word-initial) - sim(non-initial)` against train prototypes (NaN frames dropped).

Cross-correlations: `graded_metrics.py`'s methods analysis (each method at its train-best layer, z-scored over dev,
lagged per-sentence xcorr and cross-sentence null) on the devfull curves, through its own functions.

## TIMIT

RoSeg TIMIT curves re-exported with the train-tuned W to `{GRADED_OUT}/train-tuned/`; the existing dev-sample-tuned
files stay as they are.

## Progress

Every long loop logs a tqdm bar (configs per layer, utterances, folds) to the job's log under
`{W2V2_OUT}/train-dev/logs/`.

## Replaces

The `dev` / `devfull` abstractography rules that ran the scripts on `.npz` copies with in-script splits.
