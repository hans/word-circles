"""abstractography's norm-trajectory, dissimilarity and RSA measures, tuned on one LibriSpeech split, scored on another.

The methods are abstractography's own functions, imported from a clone; only the split changes: each method's
native tuning runs on train (the dissimilarity grid search on boundary F1, RSA's 5-fold layer choice) and the
selected configs predict on dev, scored with the pinned evaluator like RoSeg. Features come straight from the
`features.h5` caches through `LayerFeatures`, a lazy stand-in for abstractography's in-memory
{stem: (layers, frames, hidden)} dict. Everything is keyed by LibriSpeech id, like the caches.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import datasets
import numpy as np
import pandas as pd
from tqdm import tqdm

from word_circles.baseline_eval import textgrid_text, words_tier
from word_circles.evaluation import score_boundaries, write_predictions
from word_circles.features import feature_reader

SAMPLE_RATE = 16000
N_LAYERS = 13
META_COLUMNS = ["file", "id", "word_detail", "word_phonemic_detail"]
WORD_CSV_COLUMNS = ["item_name", "onset_time", "offset_time", "label"]
COLUMNS = {"stem": "object", "frame": "int64", "graded_score": "float64", "layer": "int64"}
PROGRESS = {"mininterval": 30}


def load_abstractography(path):
    """abstractography's modules from the clone at `path`, and its git revision."""
    path = Path(path).resolve()
    sys.path.insert(0, str(path))
    import graded_metrics
    import rsa_wbc
    import wb_classifier
    import wbc_utils

    rev = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return SimpleNamespace(wbc=wb_classifier, rsa=rsa_wbc, gm=graded_metrics, utils=wbc_utils, rev=rev or None)


def read_ids(path):
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


# ── Inputs ────────────────────────────────────────────────────────────────────

def word_rows(ex):
    """One word-CSV row per word of `ex`, in seconds; the empty-text silence entries are dropped."""
    detail = ex["word_detail"]
    return [{"item_name": ex["id"], "onset_time": start / SAMPLE_RATE, "offset_time": stop / SAMPLE_RATE, "label": text}
            for start, stop, text in zip(detail["start"], detail["stop"], detail["utterance"]) if text]


def write_inputs(dataset_dir, utts, out_dir):
    """`dataset/` (the split's metadata in `utts` order, no audio), `words.csv` and `refs/` words TextGrids."""
    ids = read_ids(utts)
    ds = datasets.load_from_disk(str(dataset_dir)).select_columns(META_COLUMNS)
    index = {utt_id: i for i, utt_id in enumerate(ds["id"])}
    missing = [i for i in ids if i not in index]
    if missing:
        raise KeyError(f"{len(missing)} of {len(ids)} utterances missing from {dataset_dir}: {missing[:5]!r}")
    ds = ds.select([index[i] for i in ids])
    out_dir = Path(out_dir)
    ds.save_to_disk(str(out_dir / "dataset"))
    pd.DataFrame([row for ex in ds for row in word_rows(ex)], columns=WORD_CSV_COLUMNS).to_csv(
        out_dir / "words.csv", index=False)
    refs = out_dir / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    for ex in ds:
        end = max(ex["word_detail"]["stop"]) / SAMPLE_RATE
        (refs / f"{ex['id']}.TextGrid").write_text(textgrid_text(words_tier(ex["word_detail"], end), end))
    n_refs = len(list(refs.glob("*.TextGrid")))
    if n_refs != len(ids):
        raise ValueError(f"{n_refs} reference TextGrids for {len(ids)} utterances")


class Utterance:
    """One utterance's loaded layers, indexed like abstractography's (layers, frames, hidden) array."""

    def __init__(self, layers, n_layers):
        self.layers = layers
        any_layer = next(iter(layers.values()))
        self.shape = (n_layers, *any_layer.shape)

    def __getitem__(self, key):
        layer, rest = (key[0], key[1:]) if isinstance(key, tuple) else (key, ())
        if layer not in self.layers:
            raise KeyError(f"layer {layer} is not loaded (loaded: {sorted(self.layers)})")
        return self.layers[layer][rest] if rest else self.layers[layer]


class LayerFeatures(Mapping):
    """{stem: Utterance} over memory-mapped cache layers, each read once; other layers raise."""

    def __init__(self, cache_dir, stems, layers, n_layers=N_LAYERS):
        reader = feature_reader(cache_dir)
        by_layer = {layer: reader.read_layer(list(stems), layer) for layer in layers}
        self.utterances = {stem: Utterance({layer: by_layer[layer][i] for layer in layers}, n_layers)
                           for i, stem in enumerate(stems)}

    def __getitem__(self, stem):
        return self.utterances[stem]

    def __iter__(self):
        return iter(self.utterances)

    def __len__(self):
        return len(self.utterances)


def load_split(ab, inputs_dir):
    """(stems, phone table keyed by id, word ground truth) of an `inputs` dir."""
    ds = datasets.load_from_disk(str(Path(inputs_dir) / "dataset"))
    stems = list(ds["id"])
    to_id = {ab.rsa.stem_for({"file": f, "id": i}): i for f, i in zip(ds["file"], ds["id"])}
    phones = ab.rsa.build_phone_df(ds)
    phones["stem"] = phones["stem"].map(to_id)
    gt = ab.wbc.load_gt_from_word_df(pd.read_csv(Path(inputs_dir) / "words.csv"))
    return stems, phones, gt


def score_rows(predictions, ref_dir, evaluator_dir, tolerances, **fields):
    rows = []
    with tempfile.TemporaryDirectory() as work:
        for tolerance in tolerances:
            result = score_boundaries(predictions, ref_dir, evaluator_dir, Path(work) / "pred", tolerance)
            rows.append({**fields, "tolerance": tolerance, **result.scores, "n_empty": len(result.empty)})
    return rows


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=1, default=float) + "\n")


def write_graded(frames, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).astype(COLUMNS).to_parquet(path, index=False)


# ── Dissimilarity / norm trajectory ───────────────────────────────────────────

def wbc_grid(ab, layer, metric_type):
    """The (metric, W, prominence) configs `grid_search` visits, in its order, read off the function itself."""
    configs = []
    original = ab.wbc.evaluate_corpus
    ab.wbc.evaluate_corpus = lambda feats, gt, layer, metric, W, P, *a, **k: (
        configs.append((metric, W, P)) or ({"f1": 0.0}, None, None))
    try:
        ab.wbc.grid_search({}, {}, [], layer, metric_type=metric_type)
    finally:
        ab.wbc.evaluate_corpus = original
    return configs


def tune_wbc(ab, inputs_dir, cache_dir, layer, metric_type, tol, out_json, out_csv):
    """abstractography's per-layer grid search (boundary F1 at `tol`) over every utterance of the split."""
    stems, _, gt = load_split(ab, inputs_dir)
    features = LayerFeatures(cache_dir, stems, [layer])
    configs = wbc_grid(ab, layer, metric_type)
    bar = tqdm(total=len(configs), desc=f"{metric_type} L{layer} configs", unit="config", **PROGRESS)
    original = ab.wbc.evaluate_corpus

    def counted(*args, **kwargs):
        result = original(*args, **kwargs)
        bar.update()
        return result

    ab.wbc.evaluate_corpus = counted
    try:
        best, grid = ab.wbc.grid_search(features, gt, stems, layer, tol=tol, metric_type=metric_type)
    finally:
        ab.wbc.evaluate_corpus = original
        bar.close()
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    grid.assign(layer=layer).to_csv(out_csv, index=False)
    write_json(out_json, {"layer": layer, **best, "metric_type": metric_type, "tolerance": tol,
                          "n_utterances": len(stems), "grid": configs, "abstractography_rev": ab.rev})


def eval_wbc(ab, inputs_dir, cache_dir, tune_jsons, refs, evaluator_dir, tolerances, out_scores, out_graded,
             out_grid_csv, out_predictions):
    """Each layer's train-tuned config on the split: pinned-evaluator scores, smoothed curves and the scored
    boundaries (`out_predictions/{layer}.json`)."""
    stems, _, _ = load_split(ab, inputs_dir)
    tuned = [json.loads(Path(p).read_text()) for p in tune_jsons]
    rows, frames = [], []
    for cfg in tuned:
        layer, metric, W, P = cfg["layer"], cfg["metric"], int(cfg["W"]), float(cfg["prominence"])
        features = LayerFeatures(cache_dir, stems, [layer])
        predictions = {}
        for stem in tqdm(stems, desc=f"{cfg['metric_type']} L{layer} utterances", unit="utt", **PROGRESS):
            x = features[stem][layer]
            predictions[stem] = ab.wbc.run_pipeline(x, metric, W, P).tolist()
            curve = ab.wbc.smooth(ab.wbc.compute_dissimilarity(x, metric), W)
            frames.append(pd.DataFrame({"stem": stem, "frame": np.arange(len(curve)), "graded_score": curve,
                                        "layer": layer}))
        write_predictions(predictions, Path(out_predictions) / f"{layer}.json")
        rows += score_rows(predictions, refs, evaluator_dir, tolerances, method=cfg["metric_type"], layer=layer,
                           config=json.dumps({"metric": metric, "W": W, "prominence": P}))
        print(f"{cfg['metric_type']} layer {layer} scored", flush=True)
    pd.DataFrame(rows).to_csv(out_scores, index=False)
    write_graded(frames, out_graded)
    columns = ["layer", "metric", "W", "prominence", "precision", "recall", "f1", "token_f1"]
    pd.DataFrame([{k: cfg.get(k) for k in columns} for cfg in tuned]).to_csv(out_grid_csv, index=False)


# ── RSA prototypes ────────────────────────────────────────────────────────────

RSA_FRAME = {"granularity": "frame", "frame_extraction": "threshold"}


def tune_rsa(ab, inputs_dir, cache_dir, layer, tol, out_json, n_folds=5, seed=42, min_count=5):
    """`rsa_wbc.py`'s pooled k-fold F1 for one layer over the split, frame-level threshold extraction."""
    _, phones, _ = load_split(ab, inputs_dir)
    features = LayerFeatures(cache_dir, list(dict.fromkeys(phones["stem"])), [layer])
    stems = sorted(phones["stem"].unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(stems)
    folds = [set(fold) for fold in np.array_split(stems, n_folds)]
    pooled = {"b_hits": 0, "b_pred": 0, "b_gt": 0, "t_correct": 0, "t_ref": 0, "t_pred_segs": 0}
    n_phones = []
    for test_stems in tqdm(folds, desc=f"rsa L{layer} folds", unit="fold", mininterval=0):
        train_df = phones[~phones["stem"].isin(test_stems)]
        test_df = phones[phones["stem"].isin(test_stems)]
        prototypes = ab.rsa.build_phoneme_vector_dict(layer, train_df, features, min_count=min_count)
        n_phones.append(len(prototypes))
        counts, _ = ab.rsa.evaluate_layer_counts(test_df, features, prototypes, layer, tol=tol, **RSA_FRAME)
        for k in pooled:
            pooled[k] += counts[k]
    write_json(out_json, {"layer": layer, "n_phones_used": float(np.mean(n_phones)),
                          **ab.utils.counts_to_metrics(pooled), "tolerance": tol, "n_folds": n_folds, "seed": seed,
                          "min_count": min_count, **RSA_FRAME, "abstractography_rev": ab.rev})


def eval_rsa(ab, train_inputs, train_cache, inputs_dir, cache_dir, tune_jsons, refs, evaluator_dir, tolerances,
             out_scores, out_graded, out_best_json, out_layers_csv, out_predictions, min_count=5):
    """Prototypes from all of train per layer, scored frame by frame on the split; the scored boundaries go to
    `out_predictions/{layer}.json`."""
    _, train_phones, _ = load_split(ab, train_inputs)
    stems, phones, _ = load_split(ab, inputs_dir)
    tuned = [json.loads(Path(p).read_text()) for p in tune_jsons]
    train_stems = list(dict.fromkeys(train_phones["stem"]))
    rows, frames = [], []
    for cfg in tuned:
        layer = cfg["layer"]
        print(f"rsa layer {layer}: building prototypes on train", flush=True)
        prototypes = ab.rsa.build_phoneme_vector_dict(layer, train_phones, LayerFeatures(train_cache, train_stems,
                                                                                        [layer]), min_count=min_count)
        features = LayerFeatures(cache_dir, stems, [layer])
        predictions = {stem: [] for stem in stems}
        groups = phones.groupby("stem")
        for stem, grp in tqdm(groups, total=groups.ngroups, desc=f"rsa L{layer} utterances", unit="utt", **PROGRESS):
            scores = ab.rsa.graded_scores_for_frames_in_sent(grp, layer, features, prototypes)
            predictions[stem] = ab.rsa.frame_boundaries_from_scores(scores, extraction="threshold").tolist()
            kept = np.where(~np.isnan(scores))[0]
            frames.append(pd.DataFrame({"stem": stem, "frame": kept, "graded_score": scores[kept], "layer": layer}))
        write_predictions(predictions, Path(out_predictions) / f"{layer}.json")
        rows += score_rows(predictions, refs, evaluator_dir, tolerances, method="rsa", layer=layer,
                           config=json.dumps({"n_prototypes": len(prototypes)}))
        print(f"rsa layer {layer} scored", flush=True)
    pd.DataFrame(rows).to_csv(out_scores, index=False)
    write_graded(frames, out_graded)
    layers = pd.DataFrame(tuned)
    layers.to_csv(out_layers_csv, index=False)
    write_json(out_best_json, layers.loc[layers["f1"].idxmax()].to_dict())


# ── Cross-correlations ────────────────────────────────────────────────────────

def xcorr(ab, inputs_dir, cache_dir, dissim_grid_csv, normtraj_grid_csv, rsa_best_json, rsa_graded, out_dir, n_jobs,
          max_lag_ms=200.0, min_overlap=10, seed=0):
    """`graded_metrics.py`'s methods analysis on the split, each method at its train-best layer."""
    gm = ab.gm
    stems, _, _ = load_split(ab, inputs_dir)
    cfgs = {"dissimilarity": gm.best_wb_classifier_config(dissim_grid_csv),
            "norm_trajectory": gm.best_wb_classifier_config(normtraj_grid_csv),
            "rsa": gm.best_rsa_config(rsa_best_json)}
    features = LayerFeatures(cache_dir, stems, sorted({c["layer"] for c in cfgs.values()}))
    frame_arrays = {"rsa": gm.zscore_dict(gm.load_rsa_frame_graded_scores(rsa_graded, cfgs["rsa"]["layer"], features)),
                    "dissimilarity": gm.zscore_dict(gm.dissimilarity_graded_scores(features, cfgs["dissimilarity"])),
                    "norm_trajectory": gm.zscore_dict(gm.dissimilarity_graded_scores(features, cfgs["norm_trajectory"]))}
    max_lag = max(1, round(max_lag_ms / (ab.utils.HOP_SAMPLES / SAMPLE_RATE * 1000)))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_sentence = gm.compute_all_xcorr(frame_arrays, max_lag=max_lag, min_overlap=min_overlap)
    per_sentence.to_csv(out_dir / "graded_metrics_xcorr_per_sentence.csv", index=False)
    gm.summarize_xcorr(per_sentence).to_csv(out_dir / "graded_metrics_xcorr_summary.csv", index=False)
    gm.save_frame_arrays(str(out_dir / "graded_metrics_frame_arrays.npz"), frame_arrays)
    print(f"null: every ordered pair of {len(stems)} sentences, n_jobs={n_jobs}", flush=True)
    null = gm.compute_null_xcorr(frame_arrays, max_lag=max_lag, min_overlap=min_overlap, n_jobs=n_jobs, seed=seed)
    null.to_parquet(out_dir / "graded_metrics_xcorr_null.parquet", index=False)
    write_json(out_dir / "config.json", {"configs": cfgs, "max_lag_ms": max_lag_ms, "max_lag_frames": max_lag,
                                         "min_overlap_frames": min_overlap, "abstractography_rev": ab.rev})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    inp = sub.add_parser("inputs", help="a split's audio-free dataset, word CSV and words TextGrids")
    inp.add_argument("dataset", type=Path, help="HF dataset dir with word_detail and word_phonemic_detail")
    inp.add_argument("utts", type=Path)
    inp.add_argument("out_dir", type=Path)

    def method(name, help):
        cmd = sub.add_parser(name, help=help)
        cmd.add_argument("--abstractography", type=Path, required=True, help="the clone")
        return cmd

    tw = method("tune-wbc", "grid search one layer on a split")
    tr = method("tune-rsa", "k-fold RSA F1 of one layer on a split")
    for cmd in (tw, tr):
        cmd.add_argument("inputs", type=Path)
        cmd.add_argument("cache_dir", type=Path)
        cmd.add_argument("out_json", type=Path)
        cmd.add_argument("--layer", type=int, required=True)
        cmd.add_argument("--tol", type=float, required=True, help="abstractography's boundary tolerance (s)")
    tw.add_argument("out_csv", type=Path)
    tw.add_argument("--metric-type", choices=["dissimilarity", "norm_trajectory"], required=True)
    ew = method("eval-wbc", "score train-tuned dissimilarity / norm trajectory on a split")
    er = method("eval-rsa", "score train-prototype RSA on a split")
    for cmd in (ew, er):
        cmd.add_argument("inputs", type=Path)
        cmd.add_argument("cache_dir", type=Path)
        cmd.add_argument("evaluator_dir", type=Path)
        cmd.add_argument("out_scores", type=Path)
        cmd.add_argument("out_graded", type=Path)
        cmd.add_argument("--predictions-dir", type=Path, required=True, help="each layer's scored boundaries")
        cmd.add_argument("--tune", type=Path, nargs="+", required=True, help="per-layer tune JSONs")
        cmd.add_argument("--tolerances", nargs="+", required=True, help="evaluator tolerances: whole = frames, else s")
    ew.add_argument("out_grid_csv", type=Path, help="per-layer train bests, as wb_classifier's grid_search_per_layer.csv")
    er.add_argument("out_best_json", type=Path)
    er.add_argument("out_layers_csv", type=Path)
    er.add_argument("--train-inputs", type=Path, required=True)
    er.add_argument("--train-cache", type=Path, required=True)
    xc = method("xcorr", "graded_metrics.py's methods cross-correlations on a split")
    for name in ("inputs", "cache_dir", "dissim_grid_csv", "normtraj_grid_csv", "rsa_best_json", "rsa_graded",
                 "out_dir"):
        xc.add_argument(name, type=Path)
    xc.add_argument("--n-jobs", type=int, default=1)
    args = parser.parse_args()

    if args.command == "inputs":
        write_inputs(args.dataset, args.utts, args.out_dir)
        return
    ab = load_abstractography(args.abstractography)
    if args.command == "tune-wbc":
        tune_wbc(ab, args.inputs, args.cache_dir, args.layer, args.metric_type, args.tol, args.out_json, args.out_csv)
    elif args.command == "tune-rsa":
        tune_rsa(ab, args.inputs, args.cache_dir, args.layer, args.tol, args.out_json)
    elif args.command == "eval-wbc":
        eval_wbc(ab, args.inputs, args.cache_dir, args.tune, args.inputs / "refs", args.evaluator_dir,
                 args.tolerances, args.out_scores, args.out_graded, args.out_grid_csv, args.predictions_dir)
    elif args.command == "eval-rsa":
        eval_rsa(ab, args.train_inputs, args.train_cache, args.inputs, args.cache_dir, args.tune, args.inputs / "refs",
                 args.evaluator_dir, args.tolerances, args.out_scores, args.out_graded, args.out_best_json,
                 args.out_layers_csv, args.predictions_dir)
    else:
        xcorr(ab, args.inputs, args.cache_dir, args.dissim_grid_csv, args.normtraj_grid_csv, args.rsa_best_json,
              args.rsa_graded, args.out_dir, args.n_jobs)


if __name__ == "__main__":
    main()
