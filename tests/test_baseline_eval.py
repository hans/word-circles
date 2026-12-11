import numpy as np
import pandas as pd
import pytest
import textgrids

from conftest import write_words_textgrid
from word_circles.baseline_eval import (SAMPLE_RATE, evaluate, pick_boundaries, select, split_stems, textgrid_text,
                                        threshold_grid, words_tier)


def phones(stem, scores):
    return pd.DataFrame({"stem": stem, "phone_idx": range(1, len(scores) + 1),
                         "start": [SAMPLE_RATE * i for i in range(1, len(scores) + 1)], "posterior": scores})


def test_split_stems_alternates_over_the_sorted_stems():
    assert split_stems(["d", "a", "c", "b", "e"]) == (["a", "c", "e"], ["b", "d"])


def test_words_tier_fills_gaps_with_empty_intervals():
    detail = {"start": [1600, 8000], "stop": [4800, 16000], "utterance": ["a", "b"]}
    assert words_tier(detail, end=1.5) == [(0.0, 0.1, ""), (0.1, 0.3, "a"), (0.3, 0.5, ""), (0.5, 1.0, "b"),
                                           (1.0, 1.5, "")]


def test_textgrid_text_parses_back_with_the_evaluators_reader(tmp_path):
    intervals = words_tier({"start": [1600], "stop": [4800], "utterance": ["a"]}, end=0.5)
    (tmp_path / "u.TextGrid").write_text(textgrid_text(intervals, 0.5))
    tier = textgrids.TextGrid(tmp_path / "u.TextGrid")["words"]
    assert [(i.xmin, i.xmax, i.text) for i in tier] == intervals


def test_threshold_picks_the_phones_at_or_above_it_at_their_onset_times():
    table = phones("u", [0.1, 0.9, 0.5, 0.9])
    assert pick_boundaries(table, "posterior", 0.5, peak=False) == {"u": [2.0, 3.0, 4.0]}


def test_peak_keeps_only_local_maxima_with_plateaus_at_their_first_phone():
    table = phones("u", [0.1, 0.9, 0.5, 0.9, 0.9, 0.2])
    assert pick_boundaries(table, "posterior", 0.5, peak=True) == {"u": [2.0, 4.0]}


def test_nan_scores_are_never_boundaries():
    table = phones("u", [np.nan, 0.9])
    assert pick_boundaries(table, "posterior", -1.0, peak=False) == {"u": [2.0]}


def test_threshold_grid_ignores_non_finite_scores_and_repeats():
    grid = threshold_grid(np.array([np.nan, -np.inf, 0.0, 0.0, 0.0, 1.0]))
    assert grid == sorted(set(grid)) and min(grid) >= 0.0 and max(grid) <= 1.0


def test_select_skips_configs_with_empty_utterances_and_ties_go_to_the_first():
    rows = [{"param_id": 0, "R": 0.9, "n_empty": 1}, {"param_id": 1, "R": 0.5, "n_empty": 0},
            {"param_id": 2, "R": 0.5, "n_empty": 0}]
    assert select(rows)["param_id"] == 1
    with pytest.raises(ValueError):
        select([rows[0]])


def test_an_utterance_without_a_scored_phone_is_scored_with_no_boundaries_and_is_not_empty(tmp_path, evaluator_dir):
    words = [(0.0, 0.2, ""), (0.2, 0.6, "hello"), (0.6, 1.0, "world"), (1.0, 1.2, "")]
    for stem in ("a-1-0000", "a-1-0001"):
        write_words_textgrid(tmp_path / f"{stem}.TextGrid", {"words": words})
    table = phones("a-1-0000", [0.1, 0.9])  # a-1-0001 has a single phone, hence no row
    result = evaluate(table, "posterior", 0.5, False, tmp_path, evaluator_dir)
    assert result["n_empty"] == 0
    assert 0 < result["R"] < 1
