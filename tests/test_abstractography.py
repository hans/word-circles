import datasets
import numpy as np
import pandas as pd
import pytest
import textgrids

from word_circles.abstractography import LayerFeatures, write_inputs
from word_circles.features import write_h5_cache

IDS = ["84-121123-0000", "84-121550-0001"]


def phone(p, start, stop):
    return {"phone": p, "start": start, "stop": stop}


@pytest.fixture
def dataset(tmp_path):
    ds = datasets.Dataset.from_dict({
        "file": ["/x/dev-clean/84/121123/84-121123-0000.wav", "/x/dev-clean/84/121550/84-121550-0001.wav"],
        "id": IDS,
        "text": ["GO ON", "HI"],
        "word_detail": [{"start": [0, 1600, 8000], "stop": [1600, 8000, 16000], "utterance": ["", "go", "<unk>"]},
                        {"start": [0], "stop": [4800], "utterance": ["hi"]}],
        "word_phonemic_detail": [[[], [phone("G", 1600, 4000), phone("OW", 4000, 8000)], []],
                                 [[phone("HH", 0, 1600), phone("AY", 1600, 4800)]]],
    })
    ds.save_to_disk(str(tmp_path / "ds"))
    return tmp_path / "ds"


def test_inputs_keep_the_split_in_utts_order_without_audio(dataset, tmp_path):
    utts = tmp_path / "utts.txt"
    utts.write_text(f"{IDS[1]}\n{IDS[0]}\n")
    write_inputs(dataset, utts, tmp_path / "out")
    meta = datasets.load_from_disk(str(tmp_path / "out" / "dataset"))
    assert meta["id"] == [IDS[1], IDS[0]]
    assert "text" not in meta.column_names
    # Silences dropped; `<unk>` is a word with real times, kept.
    assert pd.read_csv(tmp_path / "out" / "words.csv").to_dict("records") == [
        {"item_name": IDS[1], "onset_time": 0.0, "offset_time": 0.3, "label": "hi"},
        {"item_name": IDS[0], "onset_time": 0.1, "offset_time": 0.5, "label": "go"},
        {"item_name": IDS[0], "onset_time": 0.5, "offset_time": 1.0, "label": "<unk>"},
    ]


def test_refs_are_words_textgrids_named_by_id(dataset, tmp_path):
    utts = tmp_path / "utts.txt"
    utts.write_text("\n".join(IDS) + "\n")
    write_inputs(dataset, utts, tmp_path / "out")
    words = textgrids.TextGrid(str(tmp_path / "out" / "refs" / f"{IDS[0]}.TextGrid"))["words"]
    assert [(iv.xmin, iv.xmax, iv.text) for iv in words] == [(0.0, 0.1, ""), (0.1, 0.5, "go"), (0.5, 1.0, "<unk>")]


def test_inputs_fail_on_an_utterance_missing_from_the_dataset(dataset, tmp_path):
    utts = tmp_path / "utts.txt"
    utts.write_text(f"{IDS[0]}\n1-2-3\n")
    with pytest.raises(KeyError, match="1 of 2"):
        write_inputs(dataset, utts, tmp_path / "out")


def test_layer_features_index_like_abstractographys_arrays_and_refuse_other_layers(tmp_path):
    rng = np.random.default_rng(0)
    outputs = {i: [rng.standard_normal((n, 4)).astype(np.float32) for _ in range(3)] for i, n in zip(IDS, (5, 3))}
    write_h5_cache(lambda i: outputs[i], [(i, i) for i in IDS], 2, tmp_path / "cache", [0, 1, 2], {})
    features = LayerFeatures(tmp_path / "cache", IDS, [1, 2], n_layers=3)
    assert list(features) == IDS
    utt = features[IDS[0]]
    assert utt.shape == (3, 5, 4)
    np.testing.assert_array_equal(utt[2], outputs[IDS[0]][2])
    np.testing.assert_array_equal(utt[1, 1:3], outputs[IDS[0]][1][1:3])
    with pytest.raises(KeyError, match="layer 0 is not loaded"):
        utt[0]
