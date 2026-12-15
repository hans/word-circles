"""Inputs for abstractography's norm-trajectory, dissimilarity and RSA measures on a LibriSpeech sample.

abstractography reads one `<stem>.npz` of (layers, frames, hidden) features per utterance, a word CSV for
`wb_classifier.py` and an HF dataset with `word_phonemic_detail` for `rsa_wbc.py`, all keyed by its
`stem_for`: `<parent folder>_<id>` lower-cased (for LibriSpeech, `<chapter>_<speaker>-<chapter>-<utt>`).
"""

import argparse
from pathlib import Path

import datasets
import numpy as np
import pandas as pd

from word_circles.causal import timit_stem
from word_circles.features import feature_reader

SAMPLE_RATE = 16000
META_COLUMNS = ["file", "id", "word_detail", "word_phonemic_detail"]
WORD_CSV_COLUMNS = ["item_name", "onset_time", "offset_time", "label"]


def read_ids(path):
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


def word_rows(ex):
    """One `wb_classifier` word-CSV row per word of `ex`, in seconds; the empty-text silence entries are dropped."""
    stem = timit_stem(ex["file"], ex["id"])
    detail = ex["word_detail"]
    return [{"item_name": stem, "onset_time": start / SAMPLE_RATE, "offset_time": stop / SAMPLE_RATE, "label": text}
            for start, stop, text in zip(detail["start"], detail["stop"], detail["utterance"]) if text]


def write_inputs(dataset_dir, utts, out_dataset, out_csv):
    """The dataset's metadata (no audio, so `rsa_wbc.py` filters without decoding) restricted to `utts`, and its word CSV."""
    ids = read_ids(utts)
    ds = datasets.load_from_disk(str(dataset_dir)).select_columns(META_COLUMNS)
    index = {utt_id: i for i, utt_id in enumerate(ds["id"])}
    missing = [i for i in ids if i not in index]
    if missing:
        raise KeyError(f"{len(missing)} utterances missing from {dataset_dir}: {missing[:5]!r}")
    ds = ds.select([index[i] for i in ids])
    ds.save_to_disk(str(out_dataset))
    rows = [row for ex in ds for row in word_rows(ex)]
    pd.DataFrame(rows, columns=WORD_CSV_COLUMNS).to_csv(out_csv, index=False)


def write_features(cache_dir, dataset_dir, out_dir, layers):
    """`<stem>.npz` per utterance of `dataset_dir`, holding abstractography's pickled `{"features": (L, T, H)}`."""
    ds = datasets.load_from_disk(str(dataset_dir))
    reader = feature_reader(cache_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for utt_id, file in zip(ds["id"], ds["file"]):
        features = np.stack([np.asarray(reader.read([utt_id], layer)[0]) for layer in layers])
        np.savez(out_dir / f"{timit_stem(file, utt_id)}.npz", {"features": features})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    inp = sub.add_parser("inputs", help="audio-free dataset of the sample and its word CSV")
    inp.add_argument("dataset", type=Path, help="HF dataset dir with word_phonemic_detail")
    inp.add_argument("utts", type=Path, help="utterance ids, one per line")
    inp.add_argument("out_dataset", type=Path)
    inp.add_argument("out_csv", type=Path)
    feat = sub.add_parser("features", help="one abstractography .npz per utterance of an `inputs` dataset")
    feat.add_argument("cache_dir", type=Path)
    feat.add_argument("dataset", type=Path, help="the `inputs` dataset")
    feat.add_argument("out_dir", type=Path)
    feat.add_argument("--layers", type=lambda v: [int(x) for x in v.split(",")], required=True)
    args = parser.parse_args()
    if args.command == "inputs":
        write_inputs(args.dataset, args.utts, args.out_dataset, args.out_csv)
    else:
        write_features(args.cache_dir, args.dataset, args.out_dir, args.layers)


if __name__ == "__main__":
    main()
