import numpy as np
import pytest

from app.core.autotune.stats import (
    Verdict,
    adjusted_p_values,
    compare,
    judge,
    look_alpha,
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


def test_trying_more_candidates_raises_the_bar():
    rng = np.random.default_rng(3)
    base = rng.random(60)
    good = base + rng.normal(0.05, 0.15, 60)
    noise = [base + rng.normal(0, 0.15, 60) for _ in range(20)]
    alone = adjusted_p_values(base, [good])[0]
    among = adjusted_p_values(base, [good, *noise])[0]
    assert alone < among


def test_the_whole_search_rarely_accepts_when_nothing_is_better():
    # Eight useless candidates, forty questions, mostly ties, 400 searches.
    rng = np.random.default_rng(11)
    accepted = 0
    for trial in range(400):
        base = rng.integers(0, 2, 40).astype(float)
        candidates = []
        for _ in range(8):
            flip = rng.random(40) < 0.2
            candidates.append(np.where(flip, rng.integers(0, 2, 40), base))
        values = adjusted_p_values(base, candidates, draws=1000, seed=trial)
        accepted += min(values) <= 0.05
    assert accepted / 400 <= 0.08


def test_repeated_looks_spend_one_budget():
    assert sum(look_alpha(k) for k in range(1, 5000)) < 0.05
    borderline = compare(*scores(6, 0, 40))
    assert judge(borderline, look=1) is Verdict.BETTER
    assert judge(borderline, look=5) is Verdict.NOT_PROVEN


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
    with pytest.raises(ValueError):
        look_alpha(0)
