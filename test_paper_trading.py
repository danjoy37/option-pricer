import numpy as np
import pandas as pd
import pytest

from paper_trading import CARDS, CASH, DAYS, PROFILES, START_CASH, Simulation

DATES = tuple(pd.bdate_range("2026-12-21", periods=DAYS + 1).date)


def make(profile="균형형", seed=2026, sigma=0.25, fee=5.0):
    return Simulation(seed, sigma, fee, DATES, profile)


def force_path(sim, moves):
    """Overwrite the first daily log-returns (in units of the usual daily move)."""
    daily = sim.sigma / np.sqrt(252)
    rets = np.zeros(DAYS)
    rets[:len(moves)] = np.array(moves) * daily
    sim._spots = 100.0 * np.exp(np.r_[0.0, np.cumsum(rets)])


def test_month_of_trading_days():
    assert DAYS == 21
    with pytest.raises(ValueError):
        Simulation(1, 0.2, 5.0, DATES[:-1])


def test_first_picks_are_three_distinct_and_reproducible():
    a, b = make(seed=11).first_picks(), make(seed=11).first_picks()
    assert len(a) == 3 and len({r.card for r in a}) == 3
    assert [r.card for r in a] == [r.card for r in b]
    assert all("무작위" in " ".join(r.reasons) for r in a)


def test_market_moves_before_first_daily_recommendation():
    sim = make()
    sim.choose(sim.first_picks()[0])
    assert sim.day == 1 and len(sim.history) == 2
    assert len(sim.recommend()) == 3


def test_recommendations_follow_price_direction():
    for moves, wanted, word in (([2.0, 1.5], {"콜 매수", "불콜 스프레드"}, "상승"),
                                ([-2.0, -1.5], {"풋 매수", "베어풋 스프레드"}, "하락")):
        sim = make("균형형")
        force_path(sim, moves)
        sim.start(CASH)
        sim.step("유지")
        sim.step("유지")
        top = sim.recommend()[0]
        assert top.card in wanted
        assert any(word in reason for reason in top.reasons)


def test_profiles_change_the_order():
    ranks = {}
    for profile in PROFILES:
        sim = make(profile)
        force_path(sim, [2.0, 1.5])
        sim.start(CASH)
        sim.step("유지")
        sim.step("유지")
        ranks[profile] = [r.card for r in sim.recommend(n=20)]
    assert ranks["손실 회피형"].index("불콜 스프레드") < ranks["손실 회피형"].index("콜 매수")
    assert ranks["수익 추구형"].index("콜 매수") < ranks["수익 추구형"].index("불콜 스프레드")


def test_hedge_offered_when_move_goes_against_position():
    sim = make("손실 회피형")
    force_path(sim, [-2.0, -2.0])
    sim.start("콜 매수")
    sim.step("유지")
    sim.step("유지")
    recs = sim.recommend()
    hedge = [r for r in recs if r.kind == "델타 헤지"]
    assert hedge and "불리" in " ".join(hedge[0].reasons)
    keep = [r for r in sim.recommend(n=20) if r.kind == "유지"][0]
    assert "진입 후" in keep.reasons[0]


@pytest.mark.parametrize("profile", list(PROFILES))
def test_full_runs_settle_and_account_balances(profile):
    rng = np.random.default_rng(3)
    for seed in range(40):
        sim = make(profile, seed=seed, sigma=float(rng.uniform(0.1, 0.8)), fee=float(rng.uniform(0, 20)))
        sim.choose(sim.first_picks()[int(rng.integers(3))])
        while sim.day < DAYS:
            recs = sim.recommend()
            assert len(recs) == 3 and len({r.label for r in recs}) == 3
            assert all(r.reasons for r in recs)
            sim.choose(recs[int(rng.integers(3))])
        assert sim.card == CASH and sim.shares == 0
        assert len(sim.history) == DAYS + 1
        assert sim.history[-1]["계좌 가치"] == pytest.approx(sim.cash)
        assert sim.recommend() == []
        sim.benchmark_pnl()


def test_holding_first_card_matches_benchmark_without_fees():
    for card in CARDS:
        sim = make(seed=5, fee=0.0)
        sim.start(card)
        while sim.day < DAYS:
            sim.step("유지")
        assert sim.cash - START_CASH == pytest.approx(sim.benchmark_pnl())
