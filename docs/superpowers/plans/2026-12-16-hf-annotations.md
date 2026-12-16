# One annotation source: the LibriSpeech HF datasets, for graded RoSeg and the B3/B4 baselines

Follows `2026-12-15-train-tuned-dev-eval.md` (the `train_dev` target), which already tunes graded RoSeg and
abstractography's measures on the 10 h train sample and scores them on all of dev-clean against words TextGrids
built from the HF datasets. Two other sources remain: the authors' Kaldi word alignment of the train sample (RoSeg
subspace fits) and the Simon TextGrids (the dev-sample RoSeg rules and the LibriSpeech baseline scores). This plan
removes both from everything except the HuBERT RoSeg replication, which is out of scope and stays as it is.

Decisions (agreed with Jon, 2026-12-16):
1. Retire the dev-sample RoSeg rules; the train-tuned TIMIT curves become the canonical export.
2. Keep HF `<unk>` words (out-of-vocabulary words with real timings) as ordinary words in the subspace fit.
3. Tune the baselines' boundary thresholds on the 10% of train that `b3_tune` already holds out, scored by models
   fit on the other 90%; refit on all of train and score dev.

## Context for the implementer

- Repo conventions: run Python through `uv run`, never two `uv run` at once (they deadlock on uv's lock). Commit
  only your own files and check `git status` / `git diff --cached` right before each commit (other processes edit
  this repo). No provenance comments ("was X") in source. Plans live in `docs/superpowers/plans/`.
- Local machine: no GPU, no OpenGL, and no `data/librispeech-train-clean-100` (prod has it). `data/librispeech-dev-clean`
  is here; its audio column needs `torchcodec`, which is not installed, so always `select_columns` before touching rows.
- Real runs happen on prod; locally, verify with unit tests, `snakemake -n`, and a synthetic end-to-end run (see
  Verification). The `train_dev` synthetic setup from the previous plan is a good template: fake `features.h5`
  caches from `word_circles.features.write_h5_cache`, fake subspaces from `PCAProjection().fit(...)`, the dev-clean
  HF dataset standing in for train via a `--configfile` overlay (not `--config`, which turns list numbers into strings).
- Known unrelated failure: `tests/test_dissim.py::test_curves_and_peaks_match_prom_wordseg_exactly` errors before and
  after these changes.
- Measured: only 69% of Simon dev word boundaries fall within 20 ms of an HF boundary (94% within 50 ms; median offset
  0, IQR ±10 ms). That is why mixing sources breaks 20 ms comparisons.

## 1. RoSeg subspaces on HF train alignments

Now: `w2v2_labels` subsets the authors' Kaldi `.ali` (`config.alignments.train`, inside the WTT clone) to
`{W2V2_OUT}/utts/train.txt` and checks clipping; `w2v2_fit_cpca` / `w2v2_fit_leace` read that subset.

Change:
- New command (e.g. `word_circles.labels hf-ali DATASET UTTS OUT_ALI`) writing the same space-separated format with
  header `utt_id start_time word_dur word`, one row per `word_detail` entry of each utterance in `utts` order, times
  in seconds (samples / 16000), `word_dur = stop - start`. Empty-text entries become `<SIL>` (which
  `concept_analysis.annotations.alignment.is_silence` drops); `<unk>` stays a word. Use the train HF dataset
  (`train_dev.datasets.train`); fail if any utterance in `utts` is missing.
- `w2v2_labels` reads that file instead of the Kaldi one; keep its clipping check (`check_clipping`, ≤0.1% of words
  past the last feature frame) on the result.
- Check by hand on prod that the HF and Kaldi train alignments give similar word counts per utterance (report it).
- Consequence on prod: all 26 subspace fits (2 estimators × 13 layers) rerun, and everything downstream of them
  (`td_roseg_*`, `td_scores`, TIMIT exports).

## 2. Retire the dev-sample RoSeg rules

Remove `w2v2_select_dev`, `w2v2_tune_window` and `roseg_graded` (the TIMIT export tuned on the 500-utterance dev
sample, read from Simon `refs/dev`), and the `w2v2.n_utts.dev` / `w2v2.seed` config they use if nothing else does.
`all` lists `{GRADED_OUT}/roseg_{est}_frame_graded_scores.parquet`: point it (and the README's graded-RoSeg section)
at the train-tuned export `{GRADED_OUT}/train-tuned/timit/roseg_{est}_frame_graded_scores.parquet` from
`td_roseg_graded`, which becomes the canonical TIMIT file for abstractography. Keep `w2v2_extract` for `dev`? Only if
something still needs the `dev` cache; otherwise drop `dev` from the `corpus` wildcard and leave `devfull`.
`w2v2_parity` (TIMIT) is unaffected.

## 3. Baselines on HF refs, tuned on held-out train, scored on dev

Now (`baselines.librispeech` config, rules `baselines_b3_tune`, `baselines_graded`, `baselines_boundary_scores`):
the LMs train on HF train phones (fine), but `baseline_eval report` tunes threshold/peak on dev and scores dev and
"test" against Simon refs (`baselines.librispeech.refs`). The phone tables cover dev only, so every test utterance
is predicted empty (test OS ≈ −0.96): the test rows are meaningless. The current file has only B4 rows (B3 was
skipped: no config left every utterance non-empty).

Change, LibriSpeech only (TIMIT keeps its alternating dev/test protocol):
- Held-out tuning set: `baselines.split_held_out` over the train utterances in load order (every 10th held out),
  the same split `tune_discount` uses. Fit B3 (Kneser-Ney at the tuned discount) and B4 (cohort) on the other 90%,
  score the held-out 10% (phone tables only; no frames, no audio needed), and write e.g.
  `{b3,b4}_heldout_phones.parquet`.
- References: HF-derived words TextGrids. Reuse the `train_dev` inputs: `{TD}/inputs/train/refs` (subset to the
  held-out stems into its own directory, because `evaluation.check_stems` requires prediction stems == reference
  stems) and `{TD}/inputs/devfull/refs` for dev. The B3/B4 dev phone tables must cover exactly the `devfull`
  utterances (`{W2V2_OUT}/utts/devfull.txt`, all 2703); check `eval_stems` points there or at an identical list.
- Tuning: `baseline_eval.tune` / `select` per score (prior, posterior, gap) on the held-out train refs, at the
  evaluator's default tolerance (one 20 ms frame), unchanged selection rule (best R with no empty utterance).
- Scoring: the selected threshold/peak on dev with the models refit on all of train (the existing export), at every
  `train_dev.tolerances` value (20 and 50 ms; `score_boundaries(..., tolerance=...)`).
- Output: rows in `{TD}/scores/` that `td_scores` folds into `dev_scores.csv`: method `b3_prior`, `b3_posterior`,
  `b3_gap`, `b4_…`; `layer` empty or a fixed value (baselines have none) — make `td_scores`' train-score join cope;
  `train_objective` "R@20ms (held-out train)", `train_score` the held-out R, `train_selected` true. Keep a
  `boundary_eval/` dev-grid CSV per score as now, and drop the LibriSpeech "test" rows.
- If a score has no eligible config on held-out train, record that in the table (no row would hide it).
- Baseline boundaries are exact phone-onset times, so the RoSeg frame-offset convention does not apply.

## Verification (local)

- Unit tests: the `.ali` writer (format, `<SIL>`, `<unk>` kept, utts order, missing utterance fails, round-trips
  through `get_word_alignment`); held-out split matches `tune_discount`'s; the held-out refs subset; the new baseline
  rows' columns.
- `uv run pytest -q -m "not data and not gpu"`: everything passes except the known `test_dissim` error.
- `snakemake -n train_dev` with an overlay pointing `train_dev.datasets.train` at dev-clean (train is not local).
- Synthetic end-to-end run of `train_dev` including the subspace fits from the HF `.ali` (CPCA via the WTT script
  needs `third_party/wtt`, present locally) and the baselines on the dev-clean stand-in, if the baselines' audio
  loading allows it (it decodes eval audio for frame counts; skip or stub if `torchcodec` blocks it, and say so).

## Prod hand-off

`uv run snakemake -n train_dev` should list: `w2v2_labels`, 26 `w2v2_fit_*`, all `td_*`, the baseline rules, and
`w2v2_select_devfull` + the devfull `w2v2_extract` if not yet run. It must not list `select_train_utterances` or a
train/TIMIT `w2v2_extract`. Then `uv run snakemake -j16 --resources gpu=1 train_dev`; progress in
`{TD}/logs/*.log` (`tail -f … | tr '\r' '\n'`). Give Jon an ETA (the subspace fits add to the earlier ~3–4 h).
