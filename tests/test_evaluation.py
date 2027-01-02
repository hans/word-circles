import pytest

from conftest import write_words_textgrid
from word_circles.evaluation import score_boundaries

WORDS = [(0.0, 0.2, ""), (0.2, 0.6, "hello"), (0.6, 1.0, "world"), (1.0, 1.2, "")]


@pytest.fixture
def ref_dir(tmp_path):
    d = tmp_path / "refs"
    d.mkdir()
    for stem in ("a-1-0000", "a-1-0001"):
        write_words_textgrid(d / f"{stem}.TextGrid", {"words": WORDS})
    return d


def test_stem_mismatch_fails_listing_the_difference(ref_dir, evaluator_dir, tmp_path):
    predictions = {"a-1-0000": [0.6], "b-2-0000": [0.6]}
    with pytest.raises(ValueError, match=r"(?s)a-1-0001.*b-2-0000"):
        score_boundaries(predictions, ref_dir, evaluator_dir, tmp_path / "work")


def test_predicting_every_reference_end_scores_perfectly(ref_dir, evaluator_dir, tmp_path):
    # Reference boundaries are the end of every words interval, silences included.
    predictions = {stem: [0.2, 0.6, 1.0, 1.2] for stem in ("a-1-0000", "a-1-0001")}
    result = score_boundaries(predictions, ref_dir, evaluator_dir, tmp_path / "work")
    assert result.scores == pytest.approx({"precision": 1.0, "recall": 1.0, "F1": 1.0, "OS": 0.0, "R": 1.0,
                                           "token_precision": 1.0, "token_recall": 1.0, "token_F1": 1.0,
                                           "word_token_precision": 1.0, "word_token_recall": 1.0,
                                           "word_token_F1": 1.0})
    assert result.empty == []


def test_empty_prediction_scores_as_placeholder_at_one_frame_and_is_counted(ref_dir, evaluator_dir, tmp_path):
    empty = score_boundaries({"a-1-0000": [0.6], "a-1-0001": []}, ref_dir, evaluator_dir, tmp_path / "w1")
    explicit = score_boundaries({"a-1-0000": [0.6], "a-1-0001": [0.02]}, ref_dir, evaluator_dir, tmp_path / "w2")
    assert empty.scores == explicit.scores
    assert empty.empty == ["a-1-0001"]
    assert explicit.empty == []


def test_whole_tolerance_counts_frames_and_fractional_counts_seconds(ref_dir, evaluator_dir, tmp_path):
    # Every reference boundary predicted 30 ms late: outside one 20 ms frame, inside 50 ms.
    late = {stem: [0.23, 0.63, 1.03, 1.2] for stem in ("a-1-0000", "a-1-0001")}
    frame = score_boundaries(late, ref_dir, evaluator_dir, tmp_path / "w1", tolerance=1)
    seconds = score_boundaries(late, ref_dir, evaluator_dir, tmp_path / "w2", tolerance=0.05)
    assert seconds.scores["recall"] == pytest.approx(1.0)
    assert frame.scores["recall"] < 0.5


def test_token_scores_count_words_only_not_silences(ref_dir, evaluator_dir, tmp_path):
    # The words are hit but one boundary is missing inside the leading silence: the evaluator's token recall would
    # also lose the silence token (0, 0.2); the word-only recall must not.
    predictions = {stem: [0.6, 1.0] for stem in ("a-1-0000", "a-1-0001")}
    result = score_boundaries(predictions, ref_dir, evaluator_dir, tmp_path / "work")
    # (0, 0.6) misses the first word's start; (0.6, 1.0) hits the second word.
    assert result.scores["word_token_recall"] == pytest.approx(0.5)
    assert result.scores["word_token_precision"] == pytest.approx(0.5)
    assert result.scores["token_recall"] < 0.5  # the evaluator's recall is over 4 tokens, silences included


def test_token_scores_match_the_evaluator_when_the_tier_has_no_silence(evaluator_dir, tmp_path):
    from word_circles.evaluation import load_evaluator, word_token_scores

    words = [(0.0, 0.3, "a"), (0.3, 0.7, "b"), (0.7, 1.2, "c")]
    d = tmp_path / "refs"
    d.mkdir()
    for stem in ("a-1-0000", "a-1-0001"):
        write_words_textgrid(d / f"{stem}.TextGrid", {"words": words})
    be = load_evaluator(evaluator_dir)
    preds = {"a-1-0000": [0.3, 0.7, 1.2], "a-1-0001": [0.32, 0.9, 1.2]}
    ours = word_token_scores(preds, d, be, 1)
    seg = [[15, 35, 60], [16, 45, 60]]
    ref = [[15, 35, 60], [15, 35, 60]]
    theirs = be.get_p_r_f1(*be.eval_token_boundaries(seg, ref, tolerance=1))
    assert (ours["word_token_precision"], ours["word_token_recall"], ours["word_token_F1"]) == pytest.approx(theirs)


def test_token_hits_mark_each_reference_token_and_average_to_the_evaluators_token_recall(ref_dir, evaluator_dir,
                                                                                          tmp_path):
    from word_circles.evaluation import load_evaluator, token_hits

    be = load_evaluator(evaluator_dir)
    ends = [end for _, end, _ in WORDS]
    # a-1-0000 hits the two words and misses both silences; a-1-0001 is empty (scored as the 20 ms placeholder).
    preds = {"a-1-0000": [0.6, 1.0], "a-1-0001": []}
    for tolerance in (1, 0.05):
        hits = token_hits(preds, {stem: ends for stem in preds}, be, tolerance)
        assert hits["a-1-0000"].tolist() == [False, False, True, False]
        assert not hits["a-1-0001"].any()
        recall = score_boundaries(preds, ref_dir, evaluator_dir, tmp_path / "w", tolerance).scores["token_recall"]
        assert sum(h.sum() for h in hits.values()) / sum(len(h) for h in hits.values()) == pytest.approx(recall)


def test_word_token_bounds_follow_the_evaluator_on_floating_point_ties(evaluator_dir, tmp_path):
    from word_circles.evaluation import load_evaluator, word_token_scores

    # 0.14 - 0.09 is 0.05000000000000002 > 0.05, yet 0.14 <= 0.09 + 0.05: the evaluator's bounds accept it, and so
    # must ours, or a 50 ms tolerance misses predictions that are exactly 50 ms off.
    assert abs(0.14 - 0.09) > 0.05 and 0.14 <= 0.09 + 0.05
    assert abs(0.54 - 0.49) > 0.05 and 0.54 <= 0.49 + 0.05
    d = tmp_path / "refs"
    d.mkdir()
    write_words_textgrid(d / "a-1-0000.TextGrid", {"words": [(0.0, 0.09, ""), (0.09, 0.49, "a"), (0.49, 0.6, "")]})
    scores = word_token_scores({"a-1-0000": [0.14, 0.54]}, d, load_evaluator(evaluator_dir), 0.05)
    assert scores["word_token_recall"] == 1.0


def test_word_token_hits_average_to_word_token_recall(ref_dir, evaluator_dir, tmp_path):
    from word_circles.evaluation import load_evaluator, word_token_hits

    words = [(lo, hi) for lo, hi, text in WORDS if text]
    preds = {"a-1-0000": [0.6, 1.0], "a-1-0001": [0.2, 0.6, 1.0]}
    for tolerance in (1, 0.05):
        hits = word_token_hits(preds, {stem: words for stem in preds}, load_evaluator(evaluator_dir), tolerance)
        assert hits["a-1-0000"].tolist() == [False, True] and hits["a-1-0001"].tolist() == [True, True]
        recall = score_boundaries(preds, ref_dir, evaluator_dir, tmp_path / "w", tolerance).scores["word_token_recall"]
        assert sum(h.sum() for h in hits.values()) / sum(len(h) for h in hits.values()) == pytest.approx(recall)
