import numpy as np
import pandas as pd
import pytest
import textgrids

from conftest import write_words_textgrid
from word_circles.baseline_eval import (SAMPLE_RATE, TRAIN_DEV_COLUMNS, evaluate, pick_boundaries, ref_stems, select,
                                        split_stems, subset_refs, textgrid_text, threshold_grid, train_dev_rows,
                                        words_tier)
from word_circles.evaluation import read_predictions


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


def write_refs(ref_dir, stems):
    ref_dir.mkdir(parents=True, exist_ok=True)
    words = [(0.0, 0.5, ""), (0.5, 1.5, "hello"), (1.5, 2.5, "world"), (2.5, 3.5, "")]
    for stem in stems:
        write_words_textgrid(ref_dir / f"{stem}.TextGrid", {"words": words})


def test_evaluate_passes_the_tolerance_to_the_evaluator(tmp_path, evaluator_dir):
    write_refs(tmp_path, ["a-1-0000"])
    table = pd.DataFrame({"stem": "a-1-0000", "phone_idx": [1, 2], "start": [0.53 * SAMPLE_RATE, 1.53 * SAMPLE_RATE],
                          "posterior": [0.9, 0.9]})
    at_20ms = evaluate(table, "posterior", 0.5, False, tmp_path, evaluator_dir)  # 30 ms off: misses
    at_50ms = evaluate(table, "posterior", 0.5, False, tmp_path, evaluator_dir, tolerance="0.05")
    assert at_20ms["recall"] < at_50ms["recall"]


def test_subset_refs_copies_the_stems_and_fails_on_a_missing_one(tmp_path):
    write_refs(tmp_path / "all", ["a", "b", "c"])
    subset_refs(tmp_path / "all", ["a", "c"], tmp_path / "sub")
    assert ref_stems(tmp_path / "sub") == {"a", "c"}
    with pytest.raises(ValueError, match="1 of 2"):
        subset_refs(tmp_path / "all", ["a", "z"], tmp_path / "sub2")


def test_train_dev_rows_tune_on_held_out_and_score_dev_at_each_tolerance(tmp_path, evaluator_dir):
    write_refs(tmp_path / "held", ["h-1-0000"])
    write_refs(tmp_path / "dev", ["d-1-0000", "d-1-0001"])
    held = pd.DataFrame({"stem": "h-1-0000", "phone_idx": [1, 2, 3], "start": [s * SAMPLE_RATE for s in (0.5, 1.0, 1.5)],
                         "prior": [0.9, 0.1, 0.8], "posterior": [0.9, 0.1, 0.8], "gap": [np.nan] * 3})
    dev = pd.DataFrame({"stem": ["d-1-0000"] * 2 + ["d-1-0001"] * 2, "phone_idx": [1, 2, 1, 2],
                        "start": [s * SAMPLE_RATE for s in (0.5, 1.5, 0.5, 1.5)],
                        "prior": [0.9, 0.9, 0.9, 0.9], "posterior": [0.9, 0.9, 0.9, 0.9], "gap": [np.nan] * 4})
    rows = train_dev_rows({"b3": held}, {"b3": dev}, tmp_path / "held", tmp_path / "dev", ["d-1-0000", "d-1-0001"],
                          evaluator_dir, ["1", "0.05"], tmp_path / "grids", tmp_path / "preds")
    table = pd.DataFrame(rows)
    assert list(table.columns) == TRAIN_DEV_COLUMNS
    prior = table[table["method"] == "b3_prior"]
    assert prior["tolerance"].tolist() == ["1", "0.05"]
    assert prior["train_selected"].all() and (prior["train_objective"] == "R@20ms (held-out train)").all()
    assert prior["layer"].isna().all() and prior["recall"].notna().all()
    gap = table[table["method"] == "b3_gap"]  # no finite score: no eligible config, still one row per tolerance
    assert len(gap) == 2 and not gap["train_selected"].any() and gap["R"].isna().all()
    assert gap["config"].eq("no eligible config on held-out train").all()
    assert (tmp_path / "grids" / "b3_prior_heldout_grid.csv").exists()
    # The dev boundaries the scores came from, re-scorable with the evaluation CLI; none without an eligible config.
    assert read_predictions(tmp_path / "preds" / "b3_prior.json") == {"d-1-0000": [0.5, 1.5], "d-1-0001": [0.5, 1.5]}
    assert not (tmp_path / "preds" / "b3_gap.json").exists()


def test_train_dev_rows_fail_when_dev_refs_are_not_the_scored_stems(tmp_path, evaluator_dir):
    write_refs(tmp_path / "dev", ["d-1-0000"])
    with pytest.raises(ValueError, match="dev references"):
        train_dev_rows({}, {}, tmp_path / "dev", tmp_path / "dev", ["d-1-0000", "d-1-0001"], evaluator_dir, ["1"],
                       tmp_path / "grids", tmp_path / "preds")
