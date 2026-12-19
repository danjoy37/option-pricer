import numpy as np
import pandas as pd
import pytest

from models import bs_price
from strategy_analysis import heston_terminal, rank_strategies, risk_metrics


def test_risk_metrics_on_known_prices():
    # 불 콜 스프레드 100/110, 비용 4: 만기 주가 90·100이면 -4, 110·120이면 +6
    legs = (("call", 100.0, 1), ("call", 110.0, -1))
    out = risk_metrics(legs, 4.0, [90.0, 100.0, 110.0, 120.0], tail=0.25)
    assert out["loss_prob"] == 0.5
    assert out["cvar5"] == -4.0
    assert out["mean_pnl"] == 1.0


def test_heston_terminal_is_risk_neutral():
    S, T, r, q = 100.0, 0.5, 0.04, 0.01
    hp = dict(v0=0.09, kappa=2.0, theta=0.09, xi=0.6, rho=-0.6)
    st = heston_terminal(S, T, r, q, hp, n_paths=200_000, seed=1)
    fwd = S * np.exp((r - q) * T)
    assert abs(st.mean() - fwd) < 4 * st.std() / np.sqrt(len(st))


def test_heston_terminal_reduces_to_lognormal():
    """ξ가 거의 0이면 블랙–숄즈와 같은 분포 → 콜 가격이 공식과 일치"""
    S, K, T, r, sig = 100.0, 105.0, 0.25, 0.03, 0.3
    hp = dict(v0=sig**2, kappa=2.0, theta=sig**2, xi=1e-6, rho=0.0)
    st = heston_terminal(S, T, r, 0.0, hp, n_paths=400_000, seed=3)
    pay = np.exp(-r * T) * np.maximum(st - K, 0)
    assert abs(pay.mean() - bs_price(S, K, T, r, sig, 0.0, "call")) < 4 * pay.std() / np.sqrt(len(pay))


def _quotes(S=100.0, T=30 / 365, r=0.04, sig=0.4):
    rows = []
    for k in np.arange(80, 121, 5.0):
        for right in ("call", "put"):
            p = bs_price(S, k, T, r, sig, 0.0, right)
            rows.append({"K": k, "권리": right, "매수호가": max(p - 0.05, 0.01), "매도호가": p + 0.05, "거래량": 100.0})
    return pd.DataFrame(rows)


def test_rank_by_loss_probability_is_sorted():
    S, T, r, sig = 100.0, 30 / 365, 0.04, 0.4
    hp = dict(v0=sig**2, kappa=2.0, theta=sig**2, xi=1e-6, rho=0.0)
    terminal = heston_terminal(S, T, r, 0.0, hp, n_paths=50_000, seed=0)
    rows = rank_strategies(_quotes(), S, 105.0, 0, 20.0, terminal=terminal, sort_by="loss_prob")
    probs = [row["loss_prob"] for row in rows]
    assert len(rows) >= 3 and probs == sorted(probs)
    assert all(row["cvar5"] >= -row["debit"] - 1e-9 for row in rows)   # 비용을 낸 전략은 비용보다 더 잃지 않음


def test_risk_sort_needs_terminal_prices():
    with pytest.raises(ValueError):
        rank_strategies(_quotes(), 100.0, 105.0, 0, 20.0, sort_by="tail")
