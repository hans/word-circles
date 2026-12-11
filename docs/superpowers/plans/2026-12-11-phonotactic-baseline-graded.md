# Phonotactic baselines (B3, B4) as graded scores — spec

Status: B3 implemented (2026-12-11); B4 not yet. The other open item is the LibriSpeech stem
function, which waits on the LibriSpeech dataset.

Implements B3 (sublexical phone 4-gram) and B4 (lexical cohort) from `2026-12-11-baselines.md`
in their simplest form, and exports them in the graded-score parquet layout that abstractography
reads (`2026-10-22-roseg-graded-timit.md`).

## Data

- **Target corpus: LibriSpeech.** The code reads any HF dataset with the `timit-no_repeats`
  structure: `word_phonemic_detail` with start/stop in samples, plus `input_values`.
  A LibriSpeech dataset in that format is coming.
- **Development: TIMIT.** Develop and test on `data/timit-no_repeats`:
  - eval = the 499 stems in `resources/timit_stems.txt`;
  - train = the other 4541 utterances. None of them shares a sentence text with an eval stem.
- **CLI split.** The CLI takes a train dataset, an eval dataset and an optional eval stem
  list. Train utterances whose stem is in the eval list are excluded. The TIMIT run
  passes the same dataset twice.
- **Stems.** The stem function is the one piece that is corpus-specific (`stem_for` on
  TIMIT). It is picked by a `--corpus {timit,librispeech}` flag and finalised when the
  LibriSpeech dataset arrives.
- **Phones.** Read from `word_phonemic_detail`: ARPAbet, no stress, no `[SIL]`.
  - Empty words are dropped.
  - abstractography's RSA reads the same tier.

## B3 — phone 4-gram

- **Training stream.** Each utterance is the sequence `<s> <s> <s> p p p # p p # … p #`.
  - `#` sits between words and at the end of the utterance. There is no `</s>`.
  - So `#` is the only non-phone token the LM can predict.
- **LM.** Interpolated Kneser-Ney 4-gram with one discount D at every order.
  - D is tuned on the training set: every 10th training utterance is held out, and D is the
    grid value (0.5 to 0.95) with the lowest held-out log loss over all non-padding symbols.
    The LM is then refit on all training utterances. On TIMIT the tuned D is 0.7.
  - Hand-written in numpy/`collections`, with no new dependency.
  - Lower orders use continuation counts, and `<s>` padding is never predicted.
  - The full next-symbol distribution (about 40 symbols) is computed directly and checked
    to sum to 1.
- **Scores for phone t.** Oracle history h is the preceding phones plus the true `#`s.
  - prior = P(#|h)
  - posterior = P(#|h)·P(x_t|h,#) / [P(#|h)·P(x_t|h,#) + P(x_t|h)].
    This holds because P(¬#|h)·P(x_t|h,¬#) = P(x_t|h).
  - gap = log posterior − log prior.

## B4 — cohort

- **Lexicon.** The lexicon is the training word tokens' phone sequences (pronunciation
  variants are kept as they occur).
  - `mass(q)` = the number of training tokens whose pronunciation starts with q.
  - `exact(q)` = the number of training tokens whose pronunciation is exactly q.
  - Both come from a single `Counter` over prefixes.
- **Prefix.** p = the phones since the last true boundary. At a word-initial phone, p is
  the whole previous word.
- **P_init.** P_init(x) = mass((x,)) / N_tokens.
- **Scores:**
  - prior = exact(p) / mass(p)
  - a = exact(p)·P_init(x_t)
  - b = mass(p·x_t)
  - posterior = a / (a + b)
  - gap = log posterior − log prior. When the prior is 0, gap is −inf, stored as NaN.
- **Fallback.** If mass(p) = 0 (an OOV prefix) or a + b = 0, prior and posterior take B3's
  values for that phone. The phone is flagged `fallback`, and the fallback rate goes into
  the summary.
  - On TIMIT, 17% of eval word tokens are OOV, so expect a high rate there.
  - The rate should be much lower with LibriSpeech-scale training text.

## Outputs

`outputs/graded-baselines-{corpus}/`:

| file | contents |
|---|---|
| `b3_tune.json` | chosen D and the held-out log loss at every grid value |
| `{b3,b4}_{prior,posterior}_frame_graded_scores.parquet` | `stem, frame, graded_score, layer` |
| `{b3,b4}_phones.parquet` | one row per eval phone: `stem, phone_idx, phone, start, stop, label, prior, posterior, gap` (+ `fallback` for B4) |
| `summary.json` | train/eval counts, B4 fallback rate, and AUROC/AP of each score against `label` (sanity check) |

The posterior is the main score. The priors are cheap to export as well.

- **Frame layout.** Each phone's score is held over frames
  `[start//320, max(f0+1, stop//320))`, capped at `len(audio)//320`.
  - This is the same binning as abstractography's RSA frame scores.
  - Uncovered frames, which include silences and the utterance-initial phone, have no
    row, so they read as NaN.
  - Holding the score over the phone's span departs from the baselines plan, which places
    it at the phone's onset (decided 2026-12-11). A one-frame impulse would mostly fall
    below `lagged_xcorr`'s `min_overlap=10`.
- **Layer.** The same score is written once per layer, 0..12 (decided 2026-12-11).
  `graded_metrics.py` filters every file by the RSA's best layer.

## Code

- `src/word_circles/baselines.py` holds the stream building, the KN LM, the cohort, the
  scoring and the export, behind a single `export` CLI.
- Two Snakefile rules, parameterised by corpus (`baselines.<corpus>` in `config.yaml`), both
  on CPU: `baselines_b3_tune` writes `b3_tune.json`, and `baselines_b3_graded` reads it and
  writes the rest. The CLI has matching `tune` and `export` subcommands.
- `tests/test_baselines.py`, on toy data:
  - KN distributions sum to 1.
  - Tuning picks a grid value and the held-out split is deterministic.
  - The B3 posterior equals brute-force Bayes.
  - B4 hand-computed cases, including the fallback.
  - The frame layout matches the RSA binning.

## Out of scope

- B1 and B2.
- The P/R/F1, token F1 and specificity metrics.
- Re-estimating RoSeg on LibriSpeech.
