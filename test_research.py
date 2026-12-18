"""⑦ 실증 비교(option_research) 검증 테스트"""
import numpy as np
import pandas as pd
import pytest

from models import bs_price
from option_research import MODEL_LABELS, evaluate_quotes

S, T, R = 100.0, 0.25, 0.03
HP = dict(v0=0.09, kappa=2.0, theta=0.09, xi=0.3, rho=-0.5)


def bs_quotes(sigma=0.30, right="call", strikes=np.arange(82.0, 119.0, 2.0), half_spread=0.02):
    mid = np.array([bs_price(S, k, T, R, sigma, 0.0, right) for k in strikes])
    return pd.DataFrame({"K": strikes, "권리": right, "매수호가": mid - half_spread, "매도호가": mid + half_spread})


# ---------------- ⑦ 실증 비교 ----------------
def test_holdout_split_never_uses_test_contracts():
    data, metrics, _ = evaluate_quotes(bs_quotes(), S, T, R, 0.0, 0.20, HP, "call")
    assert set(data["구분"]) <= {"보정", "평가", "미사용"}
    assert (data["구분"] == "평가").sum() == metrics[0]["평가 계약 수"] > 0
    train_k = set(data.loc[data["구분"] == "보정", "K"])
    test_k = set(data.loc[data["구분"] == "평가", "K"])
    assert train_k and not (train_k & test_k)          # 보정에 쓴 행사가로 채점하지 않음


def test_calibrated_bs_recovers_true_vol_and_beats_historical():
    data, metrics, fit_vol = evaluate_quotes(bs_quotes(sigma=0.30), S, T, R, 0.0, 0.20, HP, "call")
    assert fit_vol == pytest.approx(0.30, abs=1e-3)      # 시장이 σ=30%로 매긴 가격이면 30%를 찾아야 함
    m = {row["모형"]: row for row in metrics}
    assert m[MODEL_LABELS[1]]["MAE (USD)"] < 0.01
    assert m[MODEL_LABELS[1]]["호가 범위 안 (%)"] == 100
    assert m[MODEL_LABELS[0]]["MAE (USD)"] > 10 * m[MODEL_LABELS[1]]["MAE (USD)"]   # 과거 σ=20%는 크게 틀림


def test_heston_fit_is_close_on_flat_market():
    _, metrics, _ = evaluate_quotes(bs_quotes(sigma=0.30, right="put"), S, T, R, 0.0, 0.20, HP, "put")
    heston = {row["모형"]: row for row in metrics}[MODEL_LABELS[2]]
    assert heston["MAE (USD)"] < 0.05


def test_research_needs_enough_strikes():
    with pytest.raises(ValueError):
        evaluate_quotes(bs_quotes(strikes=np.arange(96.0, 104.0, 2.0)), S, T, R, 0.0, 0.2, HP, "call")


def test_interpretation_reads_the_numbers():
    from option_research import interpret_research
    data, metrics, fit_vol = evaluate_quotes(bs_quotes(sigma=0.30), S, T, R, 0.0, 0.20, HP, "call")
    text = "\n".join(interpret_research(data, metrics, fit_vol, 0.20, S, "call"))
    assert "30.0%" in text and "20.0%" in text            # 보정 σ와 과거 σ를 그대로 씀
    assert "+10.0%p" in text
    assert "감소했습니다" in text
    assert "호가 범위 포함률" in text
    assert text == "\n".join(interpret_research(data, metrics, fit_vol, 0.20, S, "call"))


def test_interpretation_reports_increases_and_coverage_ties():
    from option_research import interpret_research

    data = pd.DataFrame({"구분": ["평가"], "호가 폭": [0.4]})
    metrics = [
        {"모형": label, "MAE (USD)": error, "호가 범위 안 (%)": 0}
        for label, error in zip(MODEL_LABELS, (1, 2, 4))
    ]
    lines = interpret_research(data, metrics, 0.30, 0.20, S, "call")
    assert "1.000 USD (100.0%) 증가" in lines[1]
    assert "2.000 USD (100.0%) 증가" in lines[2]
    assert ", ".join(MODEL_LABELS) in next(line for line in lines if "최고 호가" in line)


def test_american_adjustment_lowers_put_quotes():
    """미국형 보정을 켜면 조기행사 가치만큼 호가가 낮아지고(풋, 금리 > 0) 결과 형식은 그대로다."""
    import numpy as np
    import pandas as pd
    from models import binomial_price
    from option_research import evaluate_quotes
    S, T, r = 100.0, 0.25, 0.05
    Ks = np.arange(82.0, 119.0, 2.0)
    mids = [binomial_price(S, k, T, r, 0.3, 0.0, "put", steps=800, american=True) for k in Ks]
    q = pd.DataFrame({"K": Ks, "권리": "put", "매수호가": np.array(mids) - 0.03, "매도호가": np.array(mids) + 0.03})
    hp = dict(v0=0.09, kappa=2.0, theta=0.09, xi=0.5, rho=-0.5)
    d0, m0, v0 = evaluate_quotes(q, S, T, r, 0.0, 0.3, hp, "put")
    d1, m1, v1 = evaluate_quotes(q, S, T, r, 0.0, 0.3, hp, "put", american=True)
    assert (d1["조기행사 가치"] > 0).any()
    assert d1["중간호가"].sum() < d0["중간호가"].sum()
    assert v1 == pytest.approx(0.3, abs=0.01) and v0 > v1        # 보정하면 시장 보정 σ가 진짜 값(0.3)에 가까움
