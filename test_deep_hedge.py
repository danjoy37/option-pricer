"""딥 헤징 모듈 검증: 역전파 기울기, 손익 계산, 학습 결과의 타당성"""
import math

import numpy as np
import pytest

import deep_hedge as dh
from models import bs_price

HP = dict(v0=0.09, kappa=2.0, theta=0.09, xi=0.6, rho=-0.6)


@pytest.mark.parametrize("option", ["call", "put"])
def test_backprop_matches_finite_difference(option):
    """손으로 짠 시간 역전파 기울기가 수치미분과 같아야 한다."""
    t, S, v = dh.simulate_market(100, 30 / 365, 0.03, 0.01, 6, 64, "heston", 0.3, HP, seed=3)
    p = dh.init_params(4, (5, 4), seed=1)

    def f(pp):
        d = dh.forward(pp, t, S, v, 100, 30 / 365, 0.3, option)
        return dh.loss_and_grad_delta(d, t, S, 100, 30 / 365, 0.03, 0.01, 0.01, 0.0, option)[0]

    d, cache = dh.forward(p, t, S, v, 100, 30 / 365, 0.3, option, keep=True)
    _, gd = dh.loss_and_grad_delta(d, t, S, 100, 30 / 365, 0.03, 0.01, 0.01, 0.0, option)
    g = dh.backward(p, cache, gd, option)
    for j in range(len(p)):
        for idx in list(np.ndindex(p[j].shape))[:5]:
            e = 1e-6
            pp = [x.copy() for x in p]; pp[j][idx] += e
            pm = [x.copy() for x in p]; pm[j][idx] -= e
            num = (f(pp) - f(pm)) / (2 * e)
            assert g[j][idx] == pytest.approx(num, rel=1e-4, abs=1e-8)


def test_no_hedge_pnl_is_minus_payoff():
    t, S, _ = dh.simulate_market(100, 0.25, 0.03, 0.0, 10, 1000, "gbm", 0.2, seed=0)
    res = dh.hedge_pnl(np.zeros((S.shape[0], 10)), t, S, 100, 0.25, 0.03, 0.0, 0.01, "call")
    assert np.allclose(res["Z"], -math.exp(-0.03 * 0.25) * np.maximum(S[:, -1] - 100, 0))
    assert res["costs"].sum() == 0


def test_bs_delta_hedge_replicates_without_costs():
    """수수료가 없고 자주 조정하면, BS 가격을 받고 델타 헤지한 손익의 평균·편차가 작아야 한다."""
    S0, K, T, r, q, sig = 100, 100, 0.25, 0.03, 0.02, 0.2
    t, S, _ = dh.simulate_market(S0, T, r, q, 200, 4000, "gbm", sig, seed=5)
    d = dh.bs_delta_path(t, S, K, T, r, q, sig, "call")
    p = bs_price(S0, K, T, r, sig, q, "call") + dh.hedge_pnl(d, t, S, K, T, r, q, 0.0, "call")["Z"]
    assert abs(p.mean()) < 0.03
    assert p.std() < 0.3
    nohedge = bs_price(S0, K, T, r, sig, q, "call") - math.exp(-r * T) * np.maximum(S[:, -1] - K, 0)
    assert p.std() < 0.1 * nohedge.std()


def test_cvar():
    x = np.arange(100.0)
    assert dh.cvar(x, 0.0) == pytest.approx(x.mean())
    assert dh.cvar(x, 0.95) == pytest.approx(np.mean(x[95:]), abs=0.6)


def test_heston_paths_are_martingale():
    S0, T, r, q = 100, 0.5, 0.03, 0.01
    t, S, _ = dh.simulate_market(S0, T, r, q, 20, 40000, "heston", 0.3, HP, seed=7)
    disc = S[:, -1] * math.exp(-(r - q) * T)
    assert disc.mean() == pytest.approx(S0, abs=3 * disc.std() / math.sqrt(disc.size))


@pytest.fixture(scope="module")
def gbm_no_cost():
    return dh.run_experiment(100, 100, 30 / 365, 0.03, 0.0, model="gbm", sigma=0.3, cost=0.0,
                             n_steps=10, n_train=4000, n_test=4000, iters=120, batch=2048, seed=11)


def test_learns_bs_delta_when_costless(gbm_no_cost):
    """블랙-숄즈 시장·수수료 0이면 학습한 헤지 비율이 BS 델타에 가까워야 한다."""
    res = gbm_no_cost
    assert np.abs(res["delta_dh"] - res["delta_bs"]).mean() < 0.08
    tb = res["table"]
    assert tb["딥 헤징"]["최악 5% 평균 손익"] > tb["헤지 안 함"]["최악 5% 평균 손익"] + 5
    assert tb["딥 헤징"]["최악 5% 평균 손익"] >= tb["블랙-숄즈 델타"]["최악 5% 평균 손익"] - 0.3


def test_trades_less_with_costs():
    res = dh.run_experiment(100, 100, 30 / 365, 0.03, 0.0, model="heston", sigma=0.3, hp=HP, cost=0.01,
                            n_steps=10, n_train=4000, n_test=4000, iters=120, batch=2048, seed=12)
    tb = res["table"]
    assert tb["딥 헤징"]["평균 거래량(주)"] < tb["블랙-숄즈 델타"]["평균 거래량(주)"]
    assert tb["딥 헤징"]["최악 5% 평균 손익"] > tb["블랙-숄즈 델타"]["최악 5% 평균 손익"]
    text = dh.interpret(res)
    assert text and all(isinstance(s, str) for s in text)


def test_put_hedge_is_short_stock(gbm_no_cost):
    res = dh.run_experiment(100, 100, 30 / 365, 0.03, 0.0, option="put", model="gbm", sigma=0.3, cost=0.0,
                            n_steps=5, n_train=1000, n_test=1000, iters=10, batch=1000, seed=1)
    assert (res["delta_dh"] <= 0).all() and (res["delta_dh"] >= -1).all()


def test_pretrained_weights_reproduce_saved_results():
    """미리 학습한 가중치로 다시 평가하면 저장해 둔 결과(보고서 7절)와 같아야 한다."""
    meta = dh.load_pretrained()
    if meta is None:
        pytest.skip("pretrained 파일 없음")
    assert [c["name"] for c in meta["cases"]] == ["gbm_0", "binomial_0", "heston_0", "heston_0.002", "heston_0.005"]
    case = meta["cases"][-1]
    res = dh.run_pretrained(meta, case)
    for method in ("블랙-숄즈 델타", "딥 헤징"):
        for col in ("최악 5% 평균 손익", "평균 수수료", "평균 거래량(주)"):
            assert res["table"][method][col] == pytest.approx(case["table"][method][col], rel=1e-6, abs=1e-9)


def test_binomial_replication_is_exact():
    """이항 시장에서 이항 복제 델타로 헤지하면(수수료 0) 이항 가격을 받았을 때 손익이 모든 경로에서 0이다."""
    from models import binomial_price
    S0, K, T, r, q, sig = 100, 95, 0.25, 0.03, 0.01, 0.3
    t, S, _ = dh.simulate_market(S0, T, r, q, 20, 2000, "binomial", sig, seed=4)
    for option in ("call", "put"):
        d = dh.binomial_delta_path(t, S, K, T, r, q, sig, option)
        p = binomial_price(S0, K, T, r, sig, q, option, steps=20) + dh.hedge_pnl(d, t, S, K, T, r, q, 0.0, option)["Z"]
        assert np.abs(p).max() < 1e-9


def test_cross_evaluation_uses_training_beliefs():
    """교차 평가: 프리미엄·델타 변동성은 학습 시장 기준, 경로만 평가 시장에서 나온다."""
    kw = dict(n_steps=5, n_train=500, n_test=500, iters=5, batch=500, seed=3, cost=0.0)
    a = dh.run_experiment(100, 100, 0.1, 0.03, 0.0, model="heston", sigma=0.3, hp=HP, **kw)
    b = dh.run_experiment(100, 100, 0.1, 0.03, 0.0, model="heston", sigma=0.3, hp=HP, eval_model="gbm",
                          eval_sigma=0.3, **kw)
    assert a["premium"] == pytest.approx(b["premium"]) and a["sig_ref"] == pytest.approx(b["sig_ref"])
    assert np.allclose(b["vol"], 0.3) and not np.allclose(a["vol"], 0.3)
    assert b["settings"]["eval_model"] == "gbm"
    assert any("교차 평가" in line for line in dh.interpret(b))


def test_real_windows_shape_and_scaling():
    import pandas as pd
    rng = np.random.default_rng(0)
    idx = pd.bdate_range(end="2026-12-16", periods=300)
    close = pd.Series(50 * np.exp(np.cumsum(rng.normal(0, 0.02, 300))), index=idx)
    w = dh.real_windows(close, 30 / 365, 30, 400.0)
    assert w["days"] == 21 and w["n_steps"] == 21           # 30일 = 21거래일, 하루 한 번 재조정
    assert w["S"].shape == (300 - 20 - 21, 22)
    assert np.allclose(w["S"][:, 0], 400.0)
    i = 5
    assert w["S"][i, -1] / 400.0 == pytest.approx(close.iloc[20 + i + 21] / close.iloc[20 + i])
    assert np.isfinite(w["vol"]).all() and (w["vol"] > 0).all()


def test_evaluate_on_real_windows():
    import pandas as pd
    rng = np.random.default_rng(1)
    idx = pd.bdate_range(end="2026-12-16", periods=400)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.3 / np.sqrt(252), 400))), index=idx)
    w = dh.real_windows(close, 30 / 365, 30, 100.0)
    res = dh.run_experiment(100, 100, 30 / 365, 0.03, 0.0, model="gbm", sigma=0.3, cost=0.0, n_steps=10,
                            n_train=1000, n_test=1000, iters=20, batch=1000, seed=2, eval_paths=w)
    assert res["settings"]["eval_model"] == "real" and res["eval_info"]["n_windows"] == w["n_windows"]
    assert res["delta_dh"].shape == (w["n_windows"], 21)
    tb = res["table"]
    assert tb["블랙-숄즈 델타"]["손익 표준편차"] < tb["헤지 안 함"]["손익 표준편차"]
    assert any("실제 주가 구간" in line for line in dh.interpret(res))


def test_pretrained_on_real_windows():
    import pandas as pd
    meta = dh.load_pretrained()
    if meta is None:
        pytest.skip("pretrained 파일 없음")
    rng = np.random.default_rng(3)
    idx = pd.bdate_range(end="2026-12-16", periods=500)
    close = pd.Series(200 * np.exp(np.cumsum(rng.normal(0, 0.5 / np.sqrt(252), 500))), index=idx)
    case = next(c for c in meta["cases"] if c["name"] == "heston_0.005")
    w = dh.real_windows(close, meta["T"], meta["common"]["n_steps"], meta["S0"])
    res = dh.run_pretrained(meta, case, eval_paths=w)
    assert res["settings"]["eval_model"] == "real" and res["S"].shape[0] == w["n_windows"]
