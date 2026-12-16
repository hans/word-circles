import pytest

from concept_analysis.annotations import get_word_alignment

from word_circles.labels import check_clipping, hf_alignment, subset_alignment

ALI = """utt_id start_time word_dur word
a-1-0000 0.00 0.10 <SIL>
a-1-0000 0.10 0.30 HELLO
a-1-0000 0.40 0.30 WORLD
b-2-0000 0.00 0.50 FOO
"""


@pytest.fixture
def ali(tmp_path):
    path = tmp_path / "x-word.ali"
    path.write_text(ALI)
    return path


def test_subset_keeps_header_and_only_selected_utterances(ali, tmp_path):
    out = tmp_path / "subset.ali"
    subset_alignment(ali, ["a-1-0000"], out)
    assert out.read_text() == "".join(ALI.splitlines(keepends=True)[:4])


def test_words_overrunning_the_feature_frames_fail_above_the_threshold(ali):
    # WORLD spans frames 20-35; with 34 frames it overruns. FOO (0-25) fits in 30.
    frames = {"a-1-0000": 34, "b-2-0000": 30}
    with pytest.raises(ValueError, match="1 of 3 words"):
        check_clipping(ali, frames, max_fraction=0.001)
    assert check_clipping(ali, frames, max_fraction=0.5) == {"n_words": 3, "n_clipped": 1}
    assert check_clipping(ali, {"a-1-0000": 35, "b-2-0000": 30}, max_fraction=0.001)["n_clipped"] == 0


@pytest.fixture
def hf_dataset(tmp_path):
    import datasets

    rows = [
        {"id": "b-2-0000", "word_detail": {"start": [0, 8000], "stop": [8000, 9600], "utterance": ["foo", "<unk>"]}},
        {"id": "a-1-0000", "word_detail": {"start": [0, 1600, 6400], "stop": [1600, 6400, 11200],
                                           "utterance": ["", "hello", "world"]}},
        {"id": "c-3-0000", "word_detail": {"start": [0], "stop": [1600], "utterance": ["bar"]}},
    ]
    path = tmp_path / "hf"
    datasets.Dataset.from_list(rows).save_to_disk(str(path))
    return path


def test_hf_alignment_writes_utts_order_with_sil_and_unk(hf_dataset, tmp_path):
    out = tmp_path / "hf-word.ali"
    hf_alignment(hf_dataset, ["a-1-0000", "b-2-0000"], out)
    assert out.read_text().splitlines() == [
        "utt_id start_time word_dur word",
        "a-1-0000 0.0 0.1 <SIL>",
        "a-1-0000 0.1 0.3 hello",
        "a-1-0000 0.4 0.3 world",
        "b-2-0000 0.0 0.5 foo",
        "b-2-0000 0.5 0.1 <unk>",
    ]
    alignment = get_word_alignment(out, drop_silence=True)
    assert alignment["word"].tolist() == ["hello", "world", "foo", "<unk>"]
    assert alignment["start_time"].tolist() == [5, 20, 0, 25]
    assert alignment["end_time"].tolist() == [20, 35, 25, 30]
    assert check_clipping(out, {"a-1-0000": 35, "b-2-0000": 30}) == {"n_words": 4, "n_clipped": 0}


def test_hf_alignment_fails_on_a_missing_utterance(hf_dataset, tmp_path):
    with pytest.raises(KeyError, match="1 of 2"):
        hf_alignment(hf_dataset, ["a-1-0000", "z-9-0000"], tmp_path / "out.ali")
