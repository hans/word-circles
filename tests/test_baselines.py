import numpy as np
import pytest

from word_circles.baselines import (BOUNDARY, HOP, START, Cohort, KneserNey, auroc, average_precision, cohort_scores,
                                    frame_span, graded_frames, held_out_tables, phone_scores, split_held_out,
                                    training_stream, tune_discount, utterance_words, vocabulary)


def word(*phones):
    return [(p, 100 * i, 100 * i + 100) for i, p in enumerate(phones)]


CORPUS = [[word("A", "B"), word("C", "A", "B"), word("B")], [word("C", "B"), word("A", "B", "C")],
          [word("A", "C"), word("B", "B"), word("A")]]
STREAMS = [training_stream(words) for words in CORPUS]


@pytest.fixture
def model():
    return KneserNey(STREAMS, vocabulary(STREAMS), order=4, discount=0.75)


def test_training_stream_marks_every_word_end_and_pads_the_start():
    assert training_stream(CORPUS[1]) == [START] * 3 + ["C", "B", BOUNDARY, "A", "B", "C", BOUNDARY]


def test_empty_and_silence_words_are_dropped():
    ex = {"word_phonemic_detail": [[], [{"phone": "[SIL]", "start": 0, "stop": 1}],
                                   [{"phone": "AA", "start": 1, "stop": 2}]]}
    assert utterance_words(ex) == [[("AA", 1, 2)]]


@pytest.mark.parametrize("history", [[], ["A"], ["A", "B", BOUNDARY], [START, START, START], ["Q", "A"], ["C", "A", "B"]])
def test_distributions_sum_to_one(model, history):
    p = model.distribution(history)
    assert p.sum() == pytest.approx(1)
    assert (p > 0).all()


def test_posterior_is_bayes_over_the_two_continuations(model):
    rows = phone_scores(model, CORPUS[0])
    hist = [START] * 3
    expected = []
    for j, w in enumerate(CORPUS[0]):
        for i, (phone, _, _) in enumerate(w):
            if (j, i) != (0, 0):
                h = hist  # the history excludes the candidate boundary
                p_b = model.distribution(h)[model.index[BOUNDARY]]
                with_b = p_b * model.distribution(h + [BOUNDARY])[model.index[phone]]
                # P(not #|h) * P(x | h, not #), with the non-# continuations renormalised
                without_b = (1 - p_b) * (model.distribution(h)[model.index[phone]] / (1 - p_b))
                expected.append((p_b, with_b / (with_b + without_b)))
            hist.extend([BOUNDARY, phone] if i == 0 and j else [phone])
    np.testing.assert_allclose([(r["prior"], r["posterior"]) for r in rows], expected)
    assert [r["label"] for r in rows] == [0, 1, 0, 0, 1]
    assert [r["phone_idx"] for r in rows] == [1, 2, 3, 4, 5]


def test_oracle_history_keeps_true_boundaries_but_not_the_candidate_one(model):
    # at the first phone of word 2 the history is "<s>*3 A B" (the candidate # is not yet in it)
    rows = phone_scores(model, [word("A", "B"), word("C")])
    h = [START] * 3 + ["A", "B"]
    assert rows[1]["prior"] == pytest.approx(model.distribution(h)[model.index[BOUNDARY]])


def test_held_out_split_is_deterministic_and_disjoint_from_fit():
    fit, held = split_held_out(list(range(40)))
    assert held == [0, 10, 20, 30]
    assert not set(fit) & set(held)


def test_tuning_picks_a_grid_discount():
    best, losses = tune_discount(STREAMS * 10, discounts=(0.5, 0.9), order=3)
    assert best in losses and losses[best] == min(losses.values())


def test_frame_span_matches_the_rsa_binning():
    assert frame_span(640, 1280, 100) == (2, 4)
    assert frame_span(650, 700, 100) == (2, 3)  # at least one frame
    assert frame_span(640, 1280, 3) == (2, 3)  # capped at the audio length


def test_graded_frames_hold_scores_over_spans_and_leave_gaps_uncovered():
    df = graded_frames("u", [(2, 4), (5, 6)], [0.5, 0.7], 8, layers=[0, 1])
    assert df[df.layer == 0][["frame", "graded_score"]].values.tolist() == [[2, 0.5], [3, 0.5], [5, 0.7]]
    assert sorted(df.layer.unique()) == [0, 1]
    assert not df.duplicated(["stem", "frame", "layer"]).any()


def test_auroc_and_ap_on_a_perfect_ranking():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    assert auroc(labels, scores) == 1.0
    assert average_precision(labels, scores) == 1.0
    assert HOP == 320


def tokens(corpus):
    return [tuple(p for p, _, _ in w) for words in corpus for w in words]


def test_cohort_counts_prefix_mass_and_exact_words():
    cohort = Cohort(tokens([[word("A", "B"), word("A", "B", "C"), word("A")]]))
    assert cohort.mass[("A",)] == 3 and cohort.mass[("A", "B")] == 2 and cohort.mass[("A", "B", "C")] == 1
    assert cohort.exact[("A", "B")] == 1 and cohort.exact[("A",)] == 1 and cohort.n_tokens == 3
    assert cohort.p_init("A") == 1 and cohort.p_init("B") == 0


def test_cohort_scores_by_hand():
    cohort = Cohort(tokens([[word("A", "B"), word("A", "B", "C"), word("C")]]))
    words = [word("A", "B"), word("C"), word("A", "B", "C")]
    b3 = [{"prior": -1, "posterior": -2}] * 4
    got = cohort_scores(cohort, words, b3)
    # phone B after prefix (A,): cohort {AB, ABC}; exact(A)=0, so a = 0, b = mass(AB) = 2
    assert got[0] == {"prior": 0, "posterior": 0, "fallback": False}
    # C after prefix (A,B): exact = 1, mass = 2; a = 1 * P_init(C) = 1/3, b = mass(ABC) = 1
    assert got[1]["prior"] == pytest.approx(0.5)
    assert got[1]["posterior"] == pytest.approx((1 / 3) / (1 / 3 + 1))
    assert not got[1]["fallback"]


def test_cohort_word_initial_phone_uses_the_previous_word_as_prefix():
    cohort = Cohort(tokens([[word("A", "B"), word("A", "B", "C"), word("C")]]))
    got = cohort_scores(cohort, [word("A", "B"), word("C")], [{"prior": -1, "posterior": -2}] * 2)
    assert got[1]["prior"] == pytest.approx(0.5)  # p = (A, B)
    assert got[1]["posterior"] == pytest.approx((1 / 3) / (1 / 3 + 1))


def test_cohort_falls_back_to_b3_on_oov_prefix_and_empty_extension():
    cohort = Cohort(tokens([[word("A", "B")]]))
    b3 = [{"prior": 0.1, "posterior": 0.2}, {"prior": 0.3, "posterior": 0.4}]
    got = cohort_scores(cohort, [word("Z", "B", "A")], b3)  # prefix (Z,) is OOV; (Z,B) too
    assert got == [{"prior": 0.1, "posterior": 0.2, "fallback": True}, {"prior": 0.3, "posterior": 0.4, "fallback": True}]
    # known prefix (A,), but no word continues it with C and (A,) is not a word: a + b = 0
    assert cohort_scores(cohort, [word("A", "C")], b3[:1])[0]["fallback"]


def test_held_out_tables_score_tune_discounts_held_out_utterances_with_models_fit_on_the_rest():
    # "D" occurs only in the first (held-out) utterance: the closed vocabulary still covers it
    train = [(f"u{i:02d}", words, None) for i, words in enumerate([[word("D", "A")]] + CORPUS * 4)]
    held = split_held_out(train)[1]
    tables, stems = held_out_tables(train, discount=0.75)
    assert stems == [stem for stem, _, _ in held] == ["u00", "u10"]
    for name in ("b3", "b4"):
        assert set(tables[name]["stem"]) == set(stems)
        assert {"phone_idx", "start", "label", "prior", "posterior", "gap"} <= set(tables[name].columns)
    fit_streams = [training_stream(words) for _, words, _ in split_held_out(train)[0]]
    model = KneserNey(fit_streams, vocabulary([training_stream(w) for _, w, _ in train]), discount=0.75)
    expected = phone_scores(model, held[1][1])
    got = tables["b3"][tables["b3"]["stem"] == "u10"]
    assert got["posterior"].tolist() == pytest.approx([r["posterior"] for r in expected])
