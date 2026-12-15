import json

import datasets
import numpy as np
import pandas as pd

from word_circles.abstractography import write_features, write_inputs
from word_circles.features import write_h5_cache

FILES = ["/x/dev-clean/84/121123/84-121123-0000.wav", "/x/dev-clean/84/121550/84-121550-0001.wav"]
IDS = ["84-121123-0000", "84-121550-0001"]
STEMS = ["121123_84-121123-0000", "121550_84-121550-0001"]


def phone(p, start, stop):
    return {"phone": p, "start": start, "stop": stop}


def dataset(tmp_path):
    ds = datasets.Dataset.from_dict({
        "file": FILES,
        "id": IDS,
        "text": ["GO ON", "HI"],
        "word_detail": [{"start": [0, 1600, 8000], "stop": [1600, 8000, 16000], "utterance": ["", "go", "on"]},
                        {"start": [0], "stop": [4800], "utterance": ["hi"]}],
        "word_phonemic_detail": [[[], [phone("G", 1600, 4000), phone("OW", 4000, 8000)],
                                  [phone("AA", 8000, 12000), phone("N", 12000, 16000)]],
                                 [[phone("HH", 0, 1600), phone("AY", 1600, 4800)]]],
    })
    ds.save_to_disk(str(tmp_path / "ds"))
    return tmp_path / "ds"


def test_inputs_keep_the_sample_in_its_order_and_drop_silence_words(tmp_path):
    utts = tmp_path / "utts.txt"
    utts.write_text(f"{IDS[1]}\n{IDS[0]}\n")
    write_inputs(dataset(tmp_path), utts, tmp_path / "meta", tmp_path / "words.csv")
    meta = datasets.load_from_disk(str(tmp_path / "meta"))
    assert meta["id"] == [IDS[1], IDS[0]]
    assert "text" not in meta.column_names
    words = pd.read_csv(tmp_path / "words.csv")
    assert words.to_dict("records") == [
        {"item_name": STEMS[1], "onset_time": 0.0, "offset_time": 0.3, "label": "hi"},
        {"item_name": STEMS[0], "onset_time": 0.1, "offset_time": 0.5, "label": "go"},
        {"item_name": STEMS[0], "onset_time": 0.5, "offset_time": 1.0, "label": "on"},
    ]


def test_features_load_with_abstractographys_reader(tmp_path):
    rng = np.random.default_rng(0)
    outputs = {i: [rng.standard_normal((n, 4)).astype(np.float32) for _ in range(3)] for i, n in zip(IDS, (5, 3))}
    write_h5_cache(lambda i: outputs[i], [(i, i) for i in IDS], 2, tmp_path / "cache", [0, 1, 2], {})
    write_features(tmp_path / "cache", dataset(tmp_path), tmp_path / "npz", [0, 1, 2], "facebook/wav2vec2-base-960h",
                   "librispeech-dev")
    for utt_id, stem in zip(IDS, STEMS):
        # wbc_utils.load_all_features
        loaded = np.load(tmp_path / "npz" / f"{stem}.npz", allow_pickle=True)["arr_0"].item()["features"]
        np.testing.assert_array_equal(loaded, np.stack(outputs[utt_id]))
    assert json.loads((tmp_path / "npz" / "config.json").read_text())["dataset"] == "librispeech-dev"
