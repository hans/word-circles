"""Boundary P/R/F1, over-segmentation, R-value and token F1 for the B3/B4 baselines.

A baseline score is one number per phone. Peak picking turns it into boundaries: a phone starts a word where its
score reaches a threshold and, with `peak` on, is a local maximum among its neighbouring phones. The threshold and
`peak` are tuned on R-value (no utterance left without boundaries, ties to grid order), as for RoSeg, and scored
through the same pinned evaluator: TIMIT tunes on dev and scores test (`report`); LibriSpeech tunes on the train
utterances held out from the models and scores all of dev-clean at each tolerance (`train-dev`).
"""

import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from word_circles.evaluation import score_boundaries, write_predictions

SAMPLE_RATE = 16_000
THRESHOLD_QUANTILES = np.linspace(0.5, 0.99, 50)
SCORES = ("prior", "posterior", "gap")
METRICS = ("precision", "recall", "F1", "OS", "R", "token_precision", "token_recall", "token_F1",
           "word_token_precision", "word_token_recall", "word_token_F1")
HELD_OUT_OBJECTIVE = "R@20ms (held-out train)"
NO_ELIGIBLE = "no eligible config on held-out train"
TRAIN_DEV_COLUMNS = ["method", "layer", "tolerance", *METRICS, "n_empty", "config", "train_objective", "train_score",
                     "train_selected"]


def split_stems(stems):
    """Alternate the sorted stems between dev and test: a deterministic split for a corpus without one."""
    ordered = sorted(stems)
    return ordered[0::2], ordered[1::2]


def textgrid_text(intervals, xmax):
    """A one-tier `words` TextGrid; `intervals` are (xmin, xmax, text) and cover [0, xmax]."""
    lines = ['File type = "ooTextFile"', 'Object class = "TextGrid"', "", "xmin = 0.0", f"xmax = {xmax!r}",
             "tiers? <exists>", "size = 1", "item []:", "\titem [1]:", '\t\tclass = "IntervalTier"',
             '\t\tname = "words"', "\t\txmin = 0.0", f"\t\txmax = {xmax!r}", f"\t\tintervals: size = {len(intervals)}"]
    for i, (lo, hi, text) in enumerate(intervals, 1):
        lines += [f"\t\tintervals [{i}]:", f"\t\t\txmin = {lo!r}", f"\t\t\txmax = {hi!r}", f'\t\t\ttext = "{text}"']
    return "\n".join(lines) + "\n"


def words_tier(word_detail, end):
    """(xmin, xmax, text) intervals in seconds over [0, end], with an empty-text interval for every gap."""
    intervals, t = [], 0.0
    for start, stop, text in zip(word_detail["start"], word_detail["stop"], word_detail["utterance"]):
        lo, hi = start / SAMPLE_RATE, stop / SAMPLE_RATE
        if lo > t:
            intervals.append((t, lo, ""))
        intervals.append((lo, hi, text))
        t = hi
    if end > t:
        intervals.append((t, end, ""))
    return intervals


def timit_refs(dataset_dir, stems_path, out_dir):
    """Write `words` TextGrids for the dataset's utterances in `stems_path`, split into out_dir/{dev,test}."""
    import datasets

    from word_circles.causal import timit_stem

    keep = set(Path(stems_path).read_text().split())
    ds = datasets.load_from_disk(str(dataset_dir)).select_columns(["file", "id", "word_detail", "phonetic_detail"])
    tiers = {}
    for ex in ds:
        stem = timit_stem(ex["file"], ex["id"])
        if stem in keep:
            end = max(ex["phonetic_detail"]["stop"][-1], ex["word_detail"]["stop"][-1]) / SAMPLE_RATE
            tiers[stem] = (words_tier(ex["word_detail"], end), end)
    if set(tiers) != keep:
        raise ValueError(f"{len(keep - set(tiers))} stems in {stems_path} are not in {dataset_dir}")
    for split, split_stems_ in zip(("dev", "test"), split_stems(tiers)):
        (Path(out_dir) / split).mkdir(parents=True, exist_ok=True)
        for stem in split_stems_:
            intervals, end = tiers[stem]
            (Path(out_dir) / split / f"{stem}.TextGrid").write_text(textgrid_text(intervals, end))


def threshold_grid(scores):
    """Thresholds at the quantiles of the tuning scores, each once; non-finite scores are ignored."""
    finite = scores[np.isfinite(scores)]
    if not len(finite):
        return []
    return sorted(set(np.quantile(finite, THRESHOLD_QUANTILES).tolist()))


def pick_boundaries(table, score, threshold, peak):
    """{stem: onset times (s) of the phones whose score reaches `threshold`, and is a local peak if `peak`}."""
    predictions = {}
    for stem, rows in table.groupby("stem", sort=False):
        rows = rows.sort_values("phone_idx")
        s = rows[score].to_numpy(dtype=float)
        s = np.where(np.isfinite(s), s, -np.inf)
        hit = s >= threshold
        if peak:
            before = np.concatenate([[-np.inf], s[:-1]])
            after = np.concatenate([s[1:], [-np.inf]])
            hit &= (s > before) & (s >= after)
        predictions[stem] = (rows["start"].to_numpy()[hit] / SAMPLE_RATE).tolist()
    return predictions


def ref_stems(ref_dir):
    return {p.stem for p in Path(ref_dir).glob("*.TextGrid")}


def restrict(table, ref_dir):
    return table[table["stem"].isin(ref_stems(ref_dir))]


def subset_refs(ref_dir, stems, out_dir):
    """Copy the TextGrids of `stems` from `ref_dir` into `out_dir`."""
    missing = [stem for stem in stems if not (Path(ref_dir) / f"{stem}.TextGrid").exists()]
    if missing:
        raise ValueError(f"{len(missing)} of {len(stems)} stems have no TextGrid in {ref_dir}: {missing[:5]!r}")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for stem in stems:
        shutil.copy(Path(ref_dir) / f"{stem}.TextGrid", Path(out_dir) / f"{stem}.TextGrid")


def predict(table, score, threshold, peak, ref_dir):
    """Boundaries of every reference utterance, and the ones with no scored phone.

    A one-phone utterance has no scored phone (the first is skipped), so it has no row and nothing to predict: it is
    scored with no boundaries, and never counts as empty.
    """
    table = restrict(table, ref_dir)
    unscorable = ref_stems(ref_dir) - set(table["stem"])
    return {**pick_boundaries(table, score, threshold, peak), **{stem: [] for stem in unscorable}}, unscorable


def evaluate(table, score, threshold, peak, ref_dir, evaluator_dir, tolerance="1"):
    predictions, unscorable = predict(table, score, threshold, peak, ref_dir)
    with tempfile.TemporaryDirectory() as work:
        result = score_boundaries(predictions, ref_dir, evaluator_dir, Path(work) / "pred", tolerance)
    return {**result.scores, "n_empty": len(set(result.empty) - unscorable)}


def select(rows):
    """Best dev R-value among configs that leave no utterance empty; the first of equal maxima."""
    eligible = [r for r in rows if r["n_empty"] == 0]
    if not eligible:
        raise ValueError("no eligible config: every config leaves some utterance without boundaries")
    return max(eligible, key=lambda r: r["R"])


def tune(table, score, dev_ref_dir, evaluator_dir):
    """Tuning rows for every (threshold, peak) config, in grid order, at one 20 ms frame of tolerance."""
    dev = restrict(table, dev_ref_dir)
    rows = []
    for peak in (False, True):
        for threshold in threshold_grid(dev[score].to_numpy(dtype=float)):
            rows.append({"param_id": len(rows), "threshold": threshold, "peak": peak,
                         **evaluate(table, score, threshold, peak, dev_ref_dir, evaluator_dir)})
    return rows


def write_rows(rows, path, fieldnames=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(phones, dev_ref_dir, test_ref_dir, evaluator_dir, out_dir):
    """Tune each score on dev, then score dev and test. `phones` maps a model name to its phones parquet."""
    out_dir = Path(out_dir)
    summary = []
    for model, path in phones.items():
        table = pd.read_parquet(path)
        for score in SCORES:
            rows = tune(table, score, dev_ref_dir, evaluator_dir)
            write_rows(rows, out_dir / "boundary_eval" / f"{model}_{score}_dev_grid.csv")
            try:
                best = select(rows)
            except ValueError:
                print(f"{model} {score}: no eligible config, skipped")
                continue
            for split, ref_dir in (("dev", dev_ref_dir), ("test", test_ref_dir)):
                result = best if split == "dev" else evaluate(table, score, best["threshold"], best["peak"],
                                                              ref_dir, evaluator_dir)
                summary.append({"model": model, "score": score, "split": split, "threshold": best["threshold"],
                                "peak": best["peak"],
                                **{k: result[k] for k in ("precision", "recall", "F1", "OS", "R", "token_precision",
                                                          "token_recall", "token_F1", "n_empty")}})
    write_rows(summary, out_dir / "boundary_scores.csv")


def train_dev_rows(heldout, dev, heldout_ref_dir, dev_ref_dir, dev_stems, evaluator_dir, tolerances, grid_dir,
                   predictions_dir):
    """Each model's scores tuned on held-out train and scored on dev at every tolerance, as `td_scores` rows.

    `heldout` and `dev` map a model name to its phone tables. A score with no eligible config on held-out train
    still gets a row per tolerance, with no metrics, and no predictions. The scored dev boundaries go to
    `predictions_dir/{model}_{score}.json`.
    """
    if ref_stems(dev_ref_dir) != set(dev_stems):
        raise ValueError(f"dev references in {dev_ref_dir} are not the {len(set(dev_stems))} stems the models scored")
    rows = []
    for model, table in heldout.items():
        for score in SCORES:
            grid = tune(table, score, heldout_ref_dir, evaluator_dir)
            write_rows(grid, Path(grid_dir) / f"{model}_{score}_heldout_grid.csv",
                       None if grid else ["param_id", "threshold", "peak"])
            fields = {"method": f"{model}_{score}", "layer": None, "train_objective": HELD_OUT_OBJECTIVE}
            try:
                best = select(grid)
            except ValueError:
                print(f"{model} {score}: {NO_ELIGIBLE}", flush=True)
                rows += [{**fields, "tolerance": tolerance, "config": NO_ELIGIBLE, "train_score": None,
                          "train_selected": False} for tolerance in tolerances]
                continue
            config = json.dumps({"threshold": best["threshold"], "peak": best["peak"]})
            write_predictions(predict(dev[model], score, best["threshold"], best["peak"], dev_ref_dir)[0],
                              Path(predictions_dir) / f"{model}_{score}.json")
            for tolerance in tolerances:
                result = evaluate(dev[model], score, best["threshold"], best["peak"], dev_ref_dir, evaluator_dir,
                                  tolerance)
                rows.append({**fields, "tolerance": tolerance, **{k: result[k] for k in METRICS},
                             "n_empty": result["n_empty"], "config": config, "train_score": best["R"],
                             "train_selected": True})
            print(f"{model} {score} scored", flush=True)
    return [{column: row.get(column) for column in TRAIN_DEV_COLUMNS} for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    refs = sub.add_parser("timit-refs", help="words-tier TextGrids for TIMIT, split into dev and test")
    refs.add_argument("dataset", type=Path)
    refs.add_argument("stems", type=Path)
    refs.add_argument("out_dir", type=Path)
    rep = sub.add_parser("report", help="tune on dev, score dev and test")
    rep.add_argument("--phones", type=Path, nargs="+", required=True, help="{model}_phones.parquet files")
    rep.add_argument("--dev-refs", type=Path, required=True)
    rep.add_argument("--test-refs", type=Path, required=True)
    rep.add_argument("--evaluator", type=Path, required=True)
    rep.add_argument("out_dir", type=Path)
    td = sub.add_parser("train-dev", help="tune on held-out train, score dev at each tolerance")
    td.add_argument("--heldout-phones", type=Path, nargs="+", required=True, help="{model}_heldout_phones.parquet")
    td.add_argument("--heldout-stems", type=Path, required=True)
    td.add_argument("--train-refs", type=Path, required=True, help="train TextGrids, a superset of the held-out stems")
    td.add_argument("--dev-phones", type=Path, nargs="+", required=True, help="{model}_phones.parquet")
    td.add_argument("--dev-refs", type=Path, required=True)
    td.add_argument("--dev-stems", type=Path, required=True, help="the stems the dev phone tables were scored on")
    td.add_argument("--evaluator", type=Path, required=True)
    td.add_argument("--tolerances", nargs="+", required=True, help="evaluator tolerances: whole = frames, else s")
    td.add_argument("--heldout-refs-out", type=Path, required=True, help="where the held-out TextGrids are copied")
    td.add_argument("--grid-dir", type=Path, required=True)
    td.add_argument("--predictions-dir", type=Path, required=True, help="where each score's dev boundaries go")
    td.add_argument("out_csv", type=Path)
    args = parser.parse_args()
    if args.command == "timit-refs":
        timit_refs(args.dataset, args.stems, args.out_dir)
    elif args.command == "train-dev":
        subset_refs(args.train_refs, args.heldout_stems.read_text().split(), args.heldout_refs_out)
        heldout = {p.name.removesuffix("_heldout_phones.parquet"): pd.read_parquet(p) for p in args.heldout_phones}
        dev = {p.name.removesuffix("_phones.parquet"): pd.read_parquet(p) for p in args.dev_phones}
        rows = train_dev_rows(heldout, dev, args.heldout_refs_out, args.dev_refs, args.dev_stems.read_text().split(),
                              args.evaluator, args.tolerances, args.grid_dir, args.predictions_dir)
        write_rows(rows, args.out_csv, TRAIN_DEV_COLUMNS)
    else:
        phones = {p.name.removesuffix("_phones.parquet"): p for p in args.phones}
        report(phones, args.dev_refs, args.test_refs, args.evaluator, args.out_dir)


if __name__ == "__main__":
    main()
