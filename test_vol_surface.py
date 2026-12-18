"""볼 서피스 정밀 보정 검증: 정답을 아는 가짜 미국형 시장에서 IV·헤스톤 파라미터를 되찾는지"""
import math

import numpy as np
import pandas as pd
import pytest

import vol_surface as vs
from models import binomial_price, bs_price, heston_price, implied_vol

TRUE = dict(v0=0.16, kappa=2.0, theta=0.12, xi=0.9, rho=-0.6)
S, R, Q = 100.0, 0.04, 0.03


def test_vectorized_heston_matches_quad():
    Ks = np.array([60, 80, 95, 100, 105, 120, 150.0])
    for T in (3 / 365, 30 / 365, 1.0):
        opts = np.where(Ks < S, "put", "call")
        a = vs.heston_prices(S, Ks, T, R, Q, *[TRUE[n] for n in vs.HESTON_NAMES], opts)
        b = [heston_price(S, k, T, R, q=Q, option=o, **TRUE) for k, o in zip(Ks, opts)]
        assert np.allclose(a, b, atol=1e-6)


def test_de_americanize_recovers_sigma():
    """이항 미국형 가격(아주 촘촘한 나무)을 넣으면 그 가격을 만든 σ를 되찾아야 한다."""
    for option, K, q in (("put", 110, 0.0), ("call", 90, 0.06), ("put", 95, 0.03)):
        price = binomial_price(S, K, 0.5, R, 0.35, q, option, steps=3000, american=True)
        sig, eep, eu = vs.de_americanize(price, S, K, 0.5, R, q, option)
        assert sig == pytest.approx(0.35, abs=2e-3)
        assert eep > 0 and eu == pytest.approx(bs_price(S, K, 0.5, R, sig, q, option), abs=1e-6)
        assert implied_vol(price, S, K, 0.5, R, q, option) > sig       # 유럽형 역산은 부풀려진다


def test_no_dividend_call_has_no_premium():
    p = bs_price(S, 105, 0.5, R, 0.3, 0.0, "call")
    sig, eep, _ = vs.de_americanize(p, S, 105, 0.5, R, 0.0, "call")
    assert eep == 0.0 and sig == pytest.approx(0.3, abs=1e-6)


def _market(bad=False, seed=0):
    rng = np.random.default_rng(seed)
    items = []
    for days in (14, 45, 90, 180):
        T = days / 365
        Ks = np.arange(70.0, 131.0, 2.5)
        rows = []
        for right in ("call", "put"):
            eu = vs.heston_prices(S, Ks, T, R, Q, *[TRUE[n] for n in vs.HESTON_NAMES], np.array([right] * len(Ks)))
            for K, pe in zip(Ks, eu):
                if pe < 0.05:
                    continue
                iv = implied_vol(pe, S, K, T, R, Q, right)
                pa = pe + vs.early_exercise_premium(S, K, T, R, iv, Q, right, steps=500)
                half = max(0.02, 0.01 * pa)
                mid = pa + rng.uniform(-0.1, 0.1) * half
                rows.append((K, right, mid - half, mid + half))
        d = pd.DataFrame(rows, columns=["K", "권리", "매수호가", "매도호가"])
        items.append((f"D{days}", d, S, days, R, Q))
    if bad:
        d = items[1][1]
        i = d.index[(d["권리"] == "call") & (d["K"] == 115.0)][0]
        d.loc[i, ["매수호가", "매도호가"]] += 1.5
    return items


@pytest.fixture(scope="module")
def calibrated():
    return vs.calibrate_surface(_market(bad=True), american=True)


def test_pipeline_recovers_heston(calibrated):
    p = calibrated["heston"]["params"]
    assert p["v0"] == pytest.approx(TRUE["v0"], rel=0.05)
    assert p["rho"] == pytest.approx(TRUE["rho"], abs=0.05)
    assert p["xi"] == pytest.approx(TRUE["xi"], rel=0.1)
    assert calibrated["heston"]["rmse_holdout"] < 0.005


def test_flags_injected_butterfly_violation(calibrated):
    df = calibrated["quotes"]
    bad = df[(df["만기"] == "D45") & (df["K"] == 115.0)]
    assert (bad["검사"] != "통과").all()
    assert (df["검사"] == "통과").mean() > 0.9


def test_svi_slices_are_arbitrage_free(calibrated):
    sl = calibrated["svi"]
    assert len(sl) == 4
    assert all(s["info"]["butterfly_ok"] and s["info"]["calendar_ok"] for s in sl)
    assert all(s["info"]["rmse"] < 0.01 for s in sl)
    k = np.linspace(-0.4, 0.3, 30)
    ws = [vs.svi_total_variance(sl, k, T) for T in np.linspace(0.02, 0.6, 15)]
    assert all((b >= a - 1e-9).all() for a, b in zip(ws[:-1], ws[1:]))      # 달력 무차익


def test_american_correction_removes_bias():
    df = vs.prepare_quotes(_market(), american=True)
    df_eu = vs.prepare_quotes(_market(), american=False)
    truth = []
    for _, r in df.iterrows():
        pe = vs.heston_prices(S, [r["K"]], r["T"], R, Q, *[TRUE[n] for n in vs.HESTON_NAMES], [r["권리"]])[0]
        truth.append(implied_vol(pe, S, r["K"], r["T"], R, Q, r["권리"]))
    err_am = np.abs(df["iv"] - np.array(truth))
    assert np.median(err_am) < 0.001
    assert df_eu["iv"].mean() > df["iv"].mean()                 # 보정하지 않으면 평균적으로 높게 나옴
