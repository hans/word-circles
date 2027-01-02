"""Scoring through the pinned, unmodified s-malan evaluator.

Every boundary score in the pipeline goes through `score_boundaries`, which
writes one `.list` per utterance and runs `boundary_eval.py` as a subprocess
with `--alignment_type=words --tolerance 1` (one 20 ms frame) unless another
tolerance is given: the evaluator reads a whole number as frames and anything
else as seconds.

The evaluator's token metrics (`token_*`) treat every interval of the words tier
as a token, the empty-text silences included; the paper's numbers are scored
that way, so they stay as the evaluator reports them. `score_boundaries` adds
`word_token_*`, scored by `word_token_counts` over the words alone.
"""

import argparse
import csv
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import textgrids

# The evaluator crashes on an empty `.list`. A single boundary at frame 1 is a
# near-certain miss; a leading 0.0 would be dropped by the evaluator, and a
# last-frame placeholder would trigger its last-boundary rule.
EMPTY_PLACEHOLDER_S = 0.02

MS_PER_FRAME = 20

_OUTPUT_KEYS = {
    "Precision": "precision",
    "Recall": "recall",
    "F1": "F1",
    "Over-segmentation": "OS",
    "R-value": "R",
    "Token Precision": "token_precision",
    "Token Recall": "token_recall",
    "Token F1": "token_F1",
}
_NUMBER_RE = re.compile(r"([A-Za-z][\w -]*?): (-?[\d.]+(?:e[+-]?\d+)?|-?inf|nan)")


@dataclass
class EvalResult:
    scores: dict
    empty: list


def load_evaluator(evaluator_dir):
    """Import the pinned `boundary_eval` module, for code that reuses its formulas."""
    spec = importlib.util.spec_from_file_location("boundary_eval", Path(evaluator_dir) / "boundary_eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_stems(predictions, ref_dir):
    """Fail unless the prediction stems equal the reference TextGrid stems exactly."""
    ref_stems = {p.stem for p in Path(ref_dir).glob("*.TextGrid")}
    pred_stems = set(predictions)
    if pred_stems != ref_stems:
        missing = sorted(ref_stems - pred_stems)
        extra = sorted(pred_stems - ref_stems)
        raise ValueError(f"prediction stems != reference stems; missing: {missing}; extra: {extra}")


def word_token_counts(seg, words, tolerance):
    """(n_seg, n_ref, n_hit) of word tokens, scored as the evaluator's `eval_token_boundaries` but over words only.

    `seg` holds each utterance's predicted boundaries and `words` its (start, end) word intervals, silences left out,
    both in the units of `tolerance`. A predicted token is a pair of consecutive boundaries from 0, as in the
    evaluator. A reference word is hit by a predicted token whose start and end both lie within `tolerance` of the
    word's, each word at most once; the bounds are the evaluator's (`ref - tol <= x <= ref + tol`, not `abs(x - ref)`), which
    differ from a distance test on floating-point ties. A predicted token that misses is counted only if its midpoint lies inside a word:
    one centred in a silence cannot be told from a word and is not a false word.
    """
    n_seg = n_ref = n_hit = 0
    for boundaries, utt_words in zip(seg, words):
        hit, n_utt_seg = word_hits(boundaries, utt_words, tolerance)
        n_ref += len(utt_words)
        n_hit += int(hit.sum())
        n_seg += n_utt_seg
    return n_seg, n_ref, n_hit


def word_hits(boundaries, utt_words, tolerance):
    """One utterance's word tokens as `word_token_counts` scores them: (bool array of the words hit, n_seg)."""
    hit = np.zeros(len(utt_words), dtype=bool)
    open_words = list(enumerate(utt_words))
    n_seg = 0
    for lo, hi in zip([0, *boundaries], boundaries):
        match = next((i for i, (k, w) in enumerate(open_words) if max(0, w[0] - tolerance) <= lo <= w[0] + tolerance
                      and w[1] - tolerance <= hi <= w[1] + tolerance), None)
        if match is not None:
            hit[open_words.pop(match)[0]] = True
            n_seg += 1
        elif any(a - tolerance <= (lo + hi) / 2 <= b + tolerance for a, b in utt_words):
            n_seg += 1
    return hit, n_seg


def eval_units(be, tolerance):
    """Seconds -> the evaluator's units for `tolerance`: frames for a whole tolerance, else seconds."""
    if float(tolerance) % 1 == 0:
        return lambda seconds: int(be.get_frame_num(float(seconds), ms_per_frame=MS_PER_FRAME))
    return float


def token_hits(predictions, ref_ends, be, tolerance):
    """{stem: bool array}: which reference tokens each utterance's predicted tokens recall, as the evaluator counts.

    `ref_ends` maps each stem to the end times (seconds) of every words-tier interval, silences included: the
    evaluator's reference tokens. Matching follows its `eval_token_boundaries` (strict): a predicted token, a pair of
    consecutive boundaries from 0, hits the first still-open reference token whose start and end both lie within
    `tolerance`. The mean over all tokens is the evaluator's token recall. Empty predictions score as
    `score_boundaries` scores them, as the one-boundary placeholder.
    """
    convert = eval_units(be, tolerance)
    tol = float(tolerance)
    hits = {}
    for stem, ends in ref_ends.items():
        times = list(predictions[stem]) or [EMPTY_PLACEHOLDER_S]
        if float(times[0]) == 0.0:  # the evaluator drops a leading 0.0
            times = times[1:]
        seg = [convert(t) for t in times]
        ref = [convert(t) for t in ends]
        open_tokens = [(k, lo, hi) for k, (lo, hi) in enumerate(zip([0, *ref], ref))]
        hit = np.zeros(len(ref), dtype=bool)
        for lo, hi in zip([0, *seg], seg):
            for i, (k, ref_lo, ref_hi) in enumerate(open_tokens):
                if max(0, ref_lo - tol) <= lo <= ref_lo + tol and ref_hi - tol <= hi <= ref_hi + tol:
                    hit[k] = True
                    open_tokens.pop(i)
                    break
        hits[stem] = hit
    return hits


def word_token_scores(predictions, ref_dir, be, tolerance):
    """Word-only token precision, recall and F1 of boundary times (seconds) against the `words` tiers in `ref_dir`.

    Times and intervals are converted as the evaluator does: to frames for a whole tolerance, else left in seconds.
    """
    convert = eval_units(be, tolerance)
    seg, words = [], []
    for stem in sorted(predictions):
        times = list(predictions[stem])
        if times and float(times[0]) == 0.0:  # the evaluator drops a leading 0.0
            times = times[1:]
        seg.append([convert(t) for t in times])
        tier = textgrids.TextGrid(Path(ref_dir) / f"{stem}.TextGrid")["words"]
        words.append([(convert(iv.xmin), convert(iv.xmax)) for iv in tier if iv.text != ""])
    precision, recall, f1 = be.get_p_r_f1(*word_token_counts(seg, words, float(tolerance)))
    return {"word_token_precision": precision, "word_token_recall": recall, "word_token_F1": f1}


def word_token_hits(predictions, words, be, tolerance):
    """{stem: bool array}: which of each utterance's words (seconds, silences left out) `word_token_scores` counts as hit."""
    convert = eval_units(be, tolerance)
    hits = {}
    for stem, utt_words in words.items():
        times = list(predictions[stem]) or [EMPTY_PLACEHOLDER_S]
        if float(times[0]) == 0.0:  # the evaluator drops a leading 0.0
            times = times[1:]
        converted = [(convert(lo), convert(hi)) for lo, hi in utt_words]
        hits[stem] = word_hits([convert(t) for t in times], converted, float(tolerance))[0]
    return hits


def score_boundaries(predictions, ref_dir, evaluator_dir, work_dir, tolerance="1"):
    """Score predicted boundary times (seconds) against the `words` tier in `ref_dir`.

    `predictions` maps utterance stem to boundary times. The stems must equal
    the reference TextGrid stems exactly: the evaluator pairs files by sorted
    position and only checks counts. Returns the evaluator's metrics as
    fractions and the stems whose predictions were empty.
    """
    check_stems(predictions, ref_dir)

    pred_dir = Path(work_dir)
    if pred_dir.exists():
        shutil.rmtree(pred_dir)
    pred_dir.mkdir(parents=True)
    empty = []
    for stem in sorted(predictions):
        times = list(predictions[stem])
        if not times:
            empty.append(stem)
            times = [EMPTY_PLACEHOLDER_S]
        (pred_dir / f"{stem}.list").write_text("".join(f"{float(t)!r}\n" for t in times))

    out = subprocess.run(
        [sys.executable, str(Path(evaluator_dir) / "boundary_eval.py"), str(pred_dir), str(ref_dir),
         "--alignment_type=words", "--tolerance", str(tolerance)],
        capture_output=True, text=True, check=True,
    ).stdout
    parsed = dict(_NUMBER_RE.findall(out))
    scores = {key: float(parsed[name]) for name, key in _OUTPUT_KEYS.items()}
    scored = {stem: list(times) or [EMPTY_PLACEHOLDER_S] for stem, times in predictions.items()}
    scores.update(word_token_scores(scored, ref_dir, load_evaluator(evaluator_dir), tolerance))
    return EvalResult(scores=scores, empty=empty)


def write_scores(result, scores_path, empty_path, method):
    with open(scores_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", *result.scores])
        writer.writeheader()
        writer.writerow({"method": method, **result.scores})
    Path(empty_path).write_text(json.dumps({"n_empty": len(result.empty), "empty": result.empty}, indent=1))


def write_predictions(predictions, path):
    """Save boundary times as {stem: [seconds]}: the on-disk form every method produces."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(predictions))


def read_predictions(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(description="Score a predictions file with the pinned evaluator.")
    parser.add_argument("predictions", type=Path)
    parser.add_argument("ref_dir", type=Path)
    parser.add_argument("evaluator_dir", type=Path)
    parser.add_argument("scores", type=Path)
    parser.add_argument("empty", type=Path)
    parser.add_argument("--method", required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        result = score_boundaries(read_predictions(args.predictions), args.ref_dir, args.evaluator_dir,
                                  Path(work) / "pred")
    write_scores(result, args.scores, args.empty, method=args.method)


if __name__ == "__main__":
    main()
