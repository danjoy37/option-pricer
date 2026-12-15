"""Holdout comparison on one option snapshot at a time."""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize_scalar

from models import bs_price, heston_price


MODEL_LABELS = ("과거 변동성 BS", "시장 보정 BS", "시장 보정 헤스톤")
REQUIRED = ["K", "권리", "매수호가", "매도호가"]


def evaluate_quotes(quotes, spot, years, rate, yield_rate, sigma, hp, right):
    """Fit both market models on identical rows and score on untouched strikes."""
    if not np.isfinite([spot, years, rate, yield_rate, sigma]).all() or years <= 0 or spot <= 0 or sigma <= 0:
        raise ValueError("기초자산 가격, 잔존기간, 역사적 변동성을 확인하세요.")
    if quotes.empty or not set(REQUIRED).issubset(quotes):
        raise ValueError("해당 만기의 양방향 호가가 없습니다.")
    data = quotes.loc[quotes["권리"] == right, REQUIRED].copy()
    numeric = ["K", "매수호가", "매도호가"]
    data[numeric] = data[numeric].apply(pd.to_numeric, errors="coerce")
    data = data[np.isfinite(data[numeric]).all(axis=1) & data["K"].between(0.8 * spot, 1.2 * spot)
                & (data["매수호가"] > 0) & (data["매도호가"] >= data["매수호가"])].copy()
    data["호가 폭"] = data["매도호가"] - data["매수호가"]
    data = data.sort_values(["K", "호가 폭"]).drop_duplicates("K").reset_index(drop=True)
    data["중간호가"] = (data["매도호가"] + data["매수호가"]) / 2
    if len(data) < 8:
        raise ValueError("기준 주가 ±20% 안에 유효한 서로 다른 행사가가 8개 이상 필요합니다.")
    held_out = np.arange(len(data)) % 3 == 1
    train = data.loc[~held_out]
    if len(train) > 15:
        train = train.iloc[np.linspace(0, len(train) - 1, 15).round().astype(int)]
    strikes = train["K"].to_numpy()
    mids = train["중간호가"].to_numpy()

    def bs_at(volatility, k):
        return bs_price(spot, k, years, rate, volatility, yield_rate, right)

    opt_bs = minimize_scalar(lambda v: float(np.mean((bs_at(v, strikes) - mids)**2)),
                             bounds=(0.001, 4), method="bounded")
    if not opt_bs.success or not np.isfinite(opt_bs.fun):
        raise ValueError("블랙–숄즈 보정이 수렴하지 않았습니다.")

    def heston_at(params, ks):
        v0, xi, rho = params
        return np.array([heston_price(spot, k, years, rate, q=yield_rate, option=right,
                                       v0=v0, theta=v0, kappa=hp["kappa"], xi=xi, rho=rho)
                         for k in ks])

    lower = [0.0001, 0.01, -0.99]
    upper = [4, 3, 0.99]
    initial = np.clip([hp["v0"], hp["xi"], hp["rho"]], lower, upper)
    opt_h = least_squares(lambda p: heston_at(p, strikes) - mids, initial,
                          bounds=(lower, upper), max_nfev=40)
    if not opt_h.success or not np.isfinite(opt_h.fun).all():
        raise ValueError("헤스톤 보정이 수렴하지 않았습니다.")

    data["구분"] = "미사용"
    data.loc[train.index, "구분"] = "보정"
    data.loc[held_out, "구분"] = "평가"
    all_strikes = data["K"].to_numpy()
    data[MODEL_LABELS[0]] = bs_at(sigma, all_strikes)
    data[MODEL_LABELS[1]] = bs_at(opt_bs.x, all_strikes)
    data[MODEL_LABELS[2]] = heston_at(opt_h.x, all_strikes)
    test = data.loc[held_out]
    metrics = []
    for label in MODEL_LABELS:
        prices = test[label]
        if not np.isfinite(prices).all():
            raise ValueError("평가 가격에 계산할 수 없는 값이 있습니다.")
        metrics.append({"모형": label, "MAE (USD)": float((prices - test["중간호가"]).abs().mean()),
                        "호가 범위 안 (%)": float(prices.between(test["매수호가"], test["매도호가"]).mean() * 100),
                        "평가 계약 수": len(test)})
    return data, metrics, float(opt_bs.x)


def show_research(quotes, spot, years, rate, yield_rate, sigma, hp, right, title, explain=None):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import streamlit as st

    st.subheader("시장가격 실증 비교")
    st.caption("호가 중간값을 기준으로 비교합니다. 같은 만기의 행사가를 나눠 매 세 번째 계약을 평가에 사용합니다.")
    st.caption("시장 보정에는 동일한 계약을 사용합니다. 헤스톤의 평균회귀 속도는 고정하고 장기 분산은 초기 분산과 같게 둡니다.")
    if quotes is None or quotes.empty:
        st.info("종목과 만기를 선택해 옵션 호가를 불러오세요.")
        return

    @st.cache_data(show_spinner=False)
    def calculate(snapshot, s, t, r, q, v, settings, option):
        return evaluate_quotes(snapshot, s, t, r, q, v, settings, option)

    snapshot_key = (
        title, spot, years, rate, yield_rate, sigma, tuple(sorted(hp.items())), right,
        tuple(pd.util.hash_pandas_object(quotes, index=True)),
    )
    if st.button("실증 비교 실행", key="run_market_research"):
        st.session_state["market_research_snapshot"] = snapshot_key
    if st.session_state.get("market_research_snapshot") != snapshot_key:
        return
    try:
        with st.spinner("시장 보정 및 평가 중"):
            data, metrics, fit_vol = calculate(quotes, spot, years, rate, yield_rate, sigma, hp, right)
    except (ValueError, ArithmeticError, RuntimeError) as exc:
        st.warning(str(exc))
        return

    test = data.loc[data["구분"] == "평가"]
    train_count = int((data["구분"] == "보정").sum())
    st.caption(f"{title} · 보정 {train_count}건 · 평가 {len(test)}건 · 시장 보정 BS 변동성 {fit_vol:.2%}")
    st.dataframe(pd.DataFrame(metrics).round(3), hide_index=True)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38],
                        vertical_spacing=0.1)
    fig.add_trace(go.Scatter(x=test["K"], y=test["중간호가"], name="시장 중간호가",
                             mode="markers", marker=dict(color="#e34ba9", size=9),
                             error_y=dict(type="data", array=test["호가 폭"] / 2)),
                  row=1, col=1)
    for label, color in zip(MODEL_LABELS, ("#629dfb", "#3ebd95", "#f6b451")):
        fig.add_trace(go.Scatter(x=test["K"], y=test[label], name=label, legendgroup=label,
                                 mode="lines+markers", line=dict(color=color)), row=1, col=1)
        fig.add_trace(go.Scatter(x=test["K"], y=test[label] - test["중간호가"], name=label,
                                 legendgroup=label, showlegend=False, mode="lines+markers",
                                 line=dict(color=color)), row=2, col=1)
    fig.add_hline(y=0, line_dash="dot", row=2, col=1)
    fig.update_yaxes(title_text="가격 (USD)", row=1, col=1)
    fig.update_yaxes(title_text="모형 − 시장 (USD)", row=2, col=1)
    fig.update_xaxes(title_text="행사가격 (USD)", row=2, col=1)
    fig.update_layout(height=580, legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("두 모형 모두 유럽형으로 계산하므로, 미국형 계약에서는 조기행사의 영향도 가격 차이에 포함될 수 있습니다.")
    st.caption("평가는 같은 시점의 다른 행사가에 한정됩니다. 핑크색 점은 평가 계약의 중간호가이며 세로 막대는 매수·매도호가입니다.")

    best = min(metrics, key=lambda row: row["MAE (USD)"])
    st.write(f"이 표본의 최저 MAE는 **{best['모형']}**의 **{best['MAE (USD)']:.3f} USD**입니다.")
    if explain and st.button("AI로 실증 결과 해석", key="explain_market_research"):
        payload = dict(대상=title, 과거변동성=sigma, 보정변동성=fit_vol, 보정계약수=train_count,
                       결과=metrics, 평가행사가=test["K"].tolist(),
                       평균호가폭=float(test["호가 폭"].mean()))
        with st.spinner("계산 결과를 설명하는 중"):
            st.write(explain(payload))

