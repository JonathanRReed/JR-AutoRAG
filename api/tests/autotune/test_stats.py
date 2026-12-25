import numpy as np
import pytest

from app.core.autotune.stats import (
    FalseAnswers,
    Verdict,
    compare,
    decide,
    judge,
    too_small,
)


def scores(wins, losses, ties):
    base = [0.0] * wins + [1.0] * losses + [1.0] * ties
    new = [1.0] * wins + [0.0] * losses + [1.0] * ties
    return base, new


def test_sign_flip_matches_the_exact_sign_test():
    # Five wins and no losses: one pattern in 2**5 is as good.
    result = compare(*scores(5, 0, 4))
    assert result.p_value == pytest.approx(1 / 32)
    assert (result.wins, result.losses, result.ties) == (5, 0, 4)


def test_four_lucky_wins_are_not_proof_even_though_the_interval_clears_zero():
    result = compare(*scores(4, 0, 26))
    assert result.low > 0
    assert judge(result) is Verdict.NOT_PROVEN


def test_a_clear_gain_is_accepted_and_a_clear_loss_is_named():
    assert judge(compare(*scores(20, 3, 60))) is Verdict.BETTER
    assert judge(compare(*scores(3, 20, 60))) is Verdict.WORSE


def test_identical_setups_never_win():
    same = [0.2, 0.9, 1.0, 0.0] * 20
    result = compare(same, same)
    assert result.p_value == 1
    assert judge(result) is Verdict.NOT_PROVEN


def test_questions_from_one_document_count_as_one_piece_of_evidence():
    base, new = scores(12, 0, 0)
    assert compare(base, new).p_value < 0.001
    assert compare(base, new, ["only.pdf"] * 12).p_value == pytest.approx(0.5)


def test_cheaper_needs_enough_documents_to_rule_out_a_loss():
    same = [1.0, 0.0] * 50
    assert judge(compare(same, same), cheaper=True) is Verdict.CHEAPER
    assert judge(compare(same[:20], same[:20]), cheaper=True) is Verdict.NOT_PROVEN
    base, new = scores(5, 6, 90)
    assert judge(compare(base, new), cheaper=True) is Verdict.NOT_PROVEN


def test_more_questions_can_find_smaller_gains():
    rng = np.random.default_rng(5)
    noise = rng.normal(0, 0.3, 400)
    few = compare(np.zeros(50), noise[:50]).detectable
    many = compare(np.zeros(400), noise).detectable
    assert many < few / 2


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        compare([1, 0], [1])
    with pytest.raises(ValueError):
        compare([], [])
    with pytest.raises(ValueError):
        compare([1, float("nan")], [1, 1])
    with pytest.raises(ValueError):
        compare([1, 0], [1, 1], ["a"])


def test_cheaper_and_not_worse_needs_thirty_documents_everywhere():
    fine = FalseAnswers(40, 0, 0)
    same = [1.0, 0.0] * 90
    for documents, verdict in ((29, Verdict.NOT_PROVEN), (30, Verdict.CHEAPER)):
        result = compare(same, same, [i % documents for i in range(180)])
        assert judge(result, cheaper=True) is verdict
        said = decide(result, cheaper=True, false_answers=fine)
        assert said[0] is verdict and bool(too_small(180, documents, cheaper=True)) == (documents == 29)
    assert "from 30" in too_small(180, 29, cheaper=True)


def test_an_accepted_setup_comes_with_both_chances_of_being_luck():
    verdict, said = decide(compare(*scores(30, 0, 60)), false_answers=FalseAnswers(40, 0, 0))
    assert verdict is Verdict.BETTER and "under 2%" in said and "about 3%" in said
