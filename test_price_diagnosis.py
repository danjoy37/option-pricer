import numpy as np
import pandas as pd
import pytest

import price_diagnosis as pdg
import vol_surface as vs
from models import binomial_price, bs_price

S0, R, Q, SIG = 100.0, 0.04, 0.06, 0.30


def _american_chain(days, q=Q, sig=SIG, spread=0.02):
    """σ가 일정한 미국형 시장(이항 600단계). 호가 폭은 가격의 2%(최소 0.02)."""
    T = days / 365
    rows = []
    for k in np.arange(70, 131, 5.0):
        for right in ("call", "put"):
            p = binomial_price(S0, k, T, R, sig, q, right, steps=600, american=True)
            if p < 0.05:                     # 실제 체인처럼 거의 0인 계약은 호가가 없다고 본다
                continue
            h = max(spread * p, 0.02) / 2
            rows.append({"K": k, "권리": right, "매수호가": max(p - h, 0.005), "매도호가": p + h})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def surface():
    items = [(f"E{d}", _american_chain(d), S0, d, R, Q) for d in (30, 91, 182)]
    res = vs.calibrate_surface(items, american=True)
    table, params = pdg.fit_heston_by_expiry(res["quotes"])
    return items, res, table, params


def test_bs_vec_matches_scalar_formula():
    K = np.array([90.0, 100.0, 110.0])
    sig = np.array([0.2, 0.3, 0.4])
    opt = np.array(["call", "put", "call"])
    got = pdg.bs_vec(S0, K, 0.5, R, sig, Q, opt)
    want = [bs_price(S0, k, 0.5, R, s, Q, o) for k, s, o in zip(K, sig, opt)]
    assert np.allclose(got, want, atol=1e-12)


def test_decomposition_adds_up_and_flat_market_has_no_smile(surface):
    _, _, table, _ = surface
    dec = pdg.decompose(table, sigma_hist=0.25)
    assert len(dec) > 20
    total = dec[list(pdg.PARTS)].sum(axis=1)
    assert np.allclose(total, dec["시장 − BS(과거 σ)"], atol=1e-10)            # 네 항의 합 = 시장 − BS(과거 σ)
    # 시장 σ가 30%로 일정하므로 차이는 거의 전부 변동성 수준(25% → 30%)이고, 스마일과 남은 오차는 작다
    shares = pdg.part_shares(dec)
    assert shares["변동성 수준"] > 70
    assert dec["σ_ATM"].sub(SIG).abs().max() < 0.005
    assert dec["남은 오차"].abs().median() < dec["호가 폭 절반"].median()


def test_by_expiry_heston_recovers_flat_vol(surface):
    _, _, _, params = surface
    assert len(params) == 3
    assert params["√v0 (%)"].sub(SIG * 100).abs().max() < 1.0
    assert params["IV RMSE (%p)"].max() < 0.5


def test_dividend_illusion_is_in_itm_calls_for_dividend_stock(surface):
    items = surface[0]
    e, d, S, days, r, q = items[-1]
    ill = pdg.dividend_illusion(d, S, days / 365, r, q)
    summ = pdg.illusion_summary(ill, q)
    g = summ["by_group"]
    assert g[("call", True)] > 0.3 > g[("call", False)]                          # 배당주: 내가격 콜이 부풀려짐
    assert summ["side"] == "콜" and summ["itm"]
    err = np.abs(ill["미국형 보정 IV"] - SIG)
    assert err.median() < 0.001 and (err < 0.005).mean() > 0.9                 # 보정하면 참값 30%로 돌아옴


def test_reliability_labels_and_wide_spread():
    assert pdg.grid_label(0.5, 0.01) == "믿을 만함"
    assert pdg.grid_label(1.5, 0.01) == "주의"
    assert pdg.grid_label(3.0, 0.01) == "믿기 어려움"
    assert pdg.grid_label(0.2, 0.05) == pdg.WIDE_LABEL                           # 호가가 넓으면 판단 보류
    assert pdg.grid_label(np.nan, 0.01) == ""


def test_reliability_grid_on_flat_market(surface):
    _, _, table, _ = surface
    piv, days = pdg.reliability_grid(table)
    assert list(days.index) == ["E30", "E91", "E182"]
    share = pdg.trust_counts(piv)
    assert share["믿을 만함"] >= 80
