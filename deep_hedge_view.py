"""'④ 활용 → 딥 헤징' 화면 (Streamlit). 계산은 deep_hedge.py에 있다."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import deep_hedge as dh

COLORS = {"헤지 안 함": "#9aa0a6", "블랙-숄즈 델타": "#1f77b4", "딥 헤징": "#d62728"}


def _layout(fig, x, y, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), xaxis_title=x, yaxis_title=y,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return fig


@st.cache_resource(show_spinner=False)
def _pretrained():
    return dh.load_pretrained()


MODEL_NAME = {"gbm": "블랙-숄즈", "heston": "헤스톤", "binomial": "이항", "real": "실제 주가"}
REAL = "실제 주가 (불러온 종목, 최근 5년)"
MARKETS = {"헤스톤 (사이드바 설정)": "heston", "블랙-숄즈 (σ 일정)": "gbm", "이항모형 (매 단계 오르거나 내림)": "binomial"}
CASE_LABEL = {"gbm_0": "블랙-숄즈 · 수수료 0 (검증)", "binomial_0": "이항 · 수수료 0 (정답 있음)",
              "heston_0": "헤스톤 · 수수료 0", "heston_0.002": "헤스톤 · 수수료 0.2%", "heston_0.005": "헤스톤 · 수수료 0.5%"}
CROSS = {"same": "학습과 같은 시장", "gbm": "블랙-숄즈 시장 (σ = 헤스톤 내재변동성)", "xi_half": "헤스톤, ξ 절반",
         "rho0": "헤스톤, ρ = 0", "binomial": "이항 시장 (σ = 헤스톤 내재변동성)", "real": REAL}


@st.cache_data(ttl=3600, show_spinner="과거 주가를 받는 중…")
def _history(code, market):
    """딥 헤징 실제 주가 평가용 5년 종가 (Streamlit 서버에서 Yahoo 등으로 조회)."""
    import market_data as md
    close, src = md.fetch_prices(code, market, days=1900)
    return close, src


def _real_close(stock):
    """불러온 종목의 과거 종가. 5년 조회가 안 되면 이미 받아 둔 기록을 쓴다."""
    if not stock:
        return None, None
    try:
        close, src = _history(stock["code"], stock["market"])
        if close is not None and len(close) > 60:
            return close, f"{src} · {len(close)}거래일"
    except Exception:  # noqa: BLE001
        pass
    close = stock.get("close")
    if close is not None and len(close) > 60:
        return close, f"{stock.get('history_source', '저장된 기록')} · {len(close)}거래일"
    return None, None


@st.cache_data(show_spinner="미리 학습한 신경망으로 새 평가 경로를 계산하는 중… (몇 초)")
def _pretrained_result(name, cross="same", close=None):
    meta = _pretrained()
    case = next(c for c in meta["cases"] if c["name"] == name)
    if cross == "same":
        return dh.run_pretrained(meta, case)
    if cross == "real":
        w = dh.real_windows(close, meta["T"], meta["common"]["n_steps"], meta["S0"])
        return dh.run_pretrained(meta, case, eval_paths=w)
    hp = meta["hp"]
    iv = dh.reference_vol(meta["S0"], meta["K"], meta["T"], meta["r"], meta["q"], "heston", math.sqrt(hp["v0"]), hp)[0]
    em, es, eh = {"gbm": ("gbm", iv, hp), "binomial": ("binomial", iv, hp),
                  "xi_half": ("heston", math.sqrt(hp["v0"]), dict(hp, xi=hp["xi"] / 2)),
                  "rho0": ("heston", math.sqrt(hp["v0"]), dict(hp, rho=0.0))}[cross]
    return dh.run_pretrained(meta, case, eval_model=em, eval_sigma=es, eval_hp=eh)


def _show_pretrained(stock=None):
    meta = _pretrained()
    if not meta:
        return
    st.markdown("#### 미리 학습한 예시 (바로 보기)")
    hp = meta["hp"]
    st.caption(f"보고서 7절과 같은 설정입니다: 모의 시장에 맞춘 헤스톤(√v₀ {math.sqrt(hp['v0']) * 100:.1f}%, "
               f"ξ {hp['xi']:.2f}, ρ {hp['rho']:.2f}), 주가·행사가 {meta['S0']:.0f}, 만기 30일 콜 매도, 하루 한 번 재조정. "
               f"학습 경로 {meta['common']['n_train']:,}개로 {meta['common']['iters']}회 미리 학습한 가중치를 불러와, "
               "학습에 쓰지 않은 새 경로로 평가합니다. 사이드바 설정과는 무관합니다.")
    names = [c["name"] for c in meta["cases"]]
    pick = st.radio("학습한 시장", names, index=len(names) - 1, horizontal=True, key="dh_pre_pick",
                    format_func=lambda n: CASE_LABEL.get(n, n))
    close, close_src = _real_close(stock)
    cross_opts = [c for c in CROSS if c != "real" or close is not None] if pick.startswith("heston") else ["same"]
    cross = st.radio("평가할 시장 (교차 평가)", cross_opts, horizontal=True, key=f"dh_pre_cross_{pick}",
                     format_func=CROSS.get,
                     help="헤스톤으로 학습한 신경망을 다른 시장에서 평가해, 모형이 틀렸을 때도 쓸 만한지 봅니다.")
    if cross == "real":
        st.caption(f"실제 주가: {stock.get('name', stock.get('code'))} · {close_src}. 각 30일(21거래일) 구간의 시작가를 "
                   f"{meta['S0']:.0f}으로 맞춰, 같은 등가격 콜을 판 것으로 봅니다.")
    sel = (pick, cross, stock.get("code") if (cross == "real" and stock) else None)
    if st.button("예시 결과 보기", key="dh_pre_run"):
        st.session_state["dh_pre_show"] = sel
    shown = st.session_state.get("dh_pre_show")
    if shown:
        if tuple(shown) != sel:
            st.info("선택을 바꿨습니다. '예시 결과 보기'를 누르면 바뀝니다.")
        if shown[1] == "real":
            if close is None or shown[2] != (stock or {}).get("code"):
                st.warning("실제 주가를 다시 불러와야 합니다. '예시 결과 보기'를 누르세요.")
            else:
                _show_result(_pretrained_result(shown[0], "real", close))
        else:
            _show_result(_pretrained_result(shown[0], shown[1]))
    st.divider()
    st.markdown("#### 내 설정으로 직접 학습하기")


def show_deep_hedge(S, K, T, r, q, sigma, option, hp, seed, stock=None):
    st.subheader("딥 헤징: 옵션을 판 뒤 매일 주식을 몇 주 들고 있을까?")
    st.markdown(
        "옵션을 판 사람은 주가가 움직이면 손실을 볼 수 있어서 주식을 사거나 팔아 위험을 줄입니다(헤지). "
        "블랙-숄즈 델타는 **수수료가 없고 언제든 거래할 수 있으며 변동성이 일정할 때**의 정답입니다. "
        "딥 헤징은 이 가정을 빼고, 작은 신경망이 시뮬레이션한 주가 경로 수만 개에서 "
        "**최악의 경우 평균 손실(CVaR)이 가장 작아지는 보유량 규칙**을 직접 배웁니다 (Buehler 외, 2019).")
    with st.expander("학습 과정 한눈에 보기"):
        st.markdown(
            "1. **경로 만들기** — 헤스톤(사이드바 설정), 블랙-숄즈, 이항모형 중 하나로 학습용 주가 경로를 몬테카를로로 만듭니다.\n"
            "2. **옵션 매도 가정** — 지금 설정한 옵션 1개를 팔았다고 봅니다.\n"
            "3. **매일 결정** — 신경망이 (남은 기간, 주가/행사가, 현재 변동성, 어제 보유량)을 보고 오늘 보유량을 정합니다. "
            "보유량을 바꾸면 거래대금 × 수수료율만큼 비용이 듭니다.\n"
            "4. **채점** — 만기 손익 = 매매 손익 − 수수료 − 옵션 지급액. 최악 (1−α) 경로들의 평균 손실을 계산합니다.\n"
            "5. **학습** — 그 값이 줄어드는 방향으로 신경망 가중치를 고칩니다(역전파 + Adam).\n"
            "6. **평가** — 학습에 쓰지 않은 새 경로에서 블랙-숄즈 델타 헤지, 헤지 안 함과 비교합니다. "
            "이항 시장에서는 위험을 정확히 0으로 만드는 이항 복제 델타(정답)와도 비교하고, "
            "학습과 다른 시장에서 평가(교차 평가)할 수도 있습니다.\n\n"
            "신경망은 numpy로 직접 구현했습니다(입력 4 → 은닉 24 → 24 → 출력 1). "
            "역전파 기울기는 수치미분과 비교하는 테스트(test_deep_hedge.py)로 검증합니다.")

    _show_pretrained(stock)

    days = max(1, round(T * 365))
    c1, c2, c3 = st.columns(3)
    market = c1.radio("학습할 시장", list(MARKETS), key="dh_market")
    cost_pct = c2.number_input("수수료율 (거래대금 대비 %)", min_value=0.0, max_value=2.0, value=0.2, step=0.05,
                               key="dh_cost", help="호가 차이와 거래 수수료를 합친 비율. 0이면 이론 비교용")
    alpha = c3.selectbox("위험 기준 (최악 몇 % 평균)", [0.90, 0.95, 0.99], index=1, key="dh_alpha",
                         format_func=lambda a: f"최악 {round((1 - a) * 100)}% 평균 손실")
    c4, c5, c6 = st.columns(3)
    n_steps = int(c4.number_input("재조정 횟수", min_value=5, max_value=60, value=int(min(max(days, 5), 30)),
                                  step=1, key="dh_steps",
                                  help=f"만기까지 보유량을 다시 정하는 횟수. 만기가 {days}일이므로 30 이하이면 대략 하루 한 번입니다."))
    n_train = int(c5.select_slider("학습 경로 수", [5_000, 10_000, 20_000, 40_000], value=10_000, key="dh_ntrain"))
    iters = int(c6.select_slider("학습 반복 수", [100, 200, 300, 500], value=300, key="dh_iters"))
    model = MARKETS[market]
    hp = {k: float(v) for k, v in dict(hp).items()}
    close, close_src = _real_close(stock)
    eval_opts = ["학습과 같은 시장"] + list(MARKETS) + ([REAL] if close is not None else [])
    eval_label = st.radio("평가할 시장", eval_opts, horizontal=True, key="dh_eval",
                          help="학습과 다른 시장을 고르면 교차 평가입니다. 헤스톤은 사이드바 값, 블랙-숄즈·이항은 σ를 씁니다. "
                               "실제 주가는 불러온 종목의 과거 종가를 만기 길이로 잘라 씁니다.")
    eval_paths = None
    if eval_label == REAL:
        eval_paths = dh.real_windows(close, T, n_steps, S)
        if eval_paths is None or eval_paths["n_windows"] < 30:
            st.warning("과거 주가가 만기에 비해 짧아 실제 주가 구간을 충분히 만들 수 없습니다. 만기를 줄이거나 다른 시장을 고르세요.")
            eval_paths = None
        else:
            if eval_paths["n_independent"] < 10:
                st.warning(f"만기가 길어 서로 겹치지 않는 구간이 {eval_paths['n_independent']}개뿐입니다. "
                           "결과를 믿기 어려우니 사이드바 만기를 30~90일로 줄여 보세요.")
            st.caption(f"실제 주가: {close_src} · {eval_paths['days']}거래일 구간 {eval_paths['n_windows']}개 "
                       f"(독립 구간 약 {eval_paths['n_independent']}개) · 시작가를 현재 주가로 맞춰 씁니다.")
    eval_model, eval_hp = (model, hp) if eval_label in ("학습과 같은 시장", REAL) else (MARKETS[eval_label], hp)
    if eval_label != REAL and eval_model == "heston":
        with st.expander("평가 시장의 헤스톤 ξ·ρ 바꾸기 (선택)"):
            e1, e2 = st.columns(2)
            exi = e1.number_input("평가 시장 ξ", min_value=0.01, max_value=5.0, value=float(hp["xi"]), step=0.05, key="dh_exi")
            erho = e2.number_input("평가 시장 ρ", min_value=-0.99, max_value=0.99, value=float(hp["rho"]), step=0.05,
                                   key="dh_erho")
            eval_hp = dict(hp, xi=float(exi), rho=float(erho))
    st.caption(f"평가는 학습과 다른 새 경로 {n_train:,}개로 합니다 · 시드 {seed}(학습), {seed + 1}(평가) · "
               f"학습 시간은 약 {max(5, round(iters * n_steps * 0.002))}초입니다.")
    key = (S, K, T, r, q, sigma, option, tuple(sorted(hp.items())), model, eval_label, tuple(sorted(eval_hp.items())),
           cost_pct, alpha, n_steps, n_train, iters, seed, (stock or {}).get("code") if eval_paths else None)

    if st.button("딥 헤징 학습 시작", type="primary", key="dh_run"):
        bar = st.progress(0.0, text="학습 준비 중…")

        def progress(i, n, loss):
            bar.progress(i / n, text=f"학습 {i}/{n}회 · 현재 위험값 {loss:.3f}")

        with st.spinner("신경망을 학습하는 중입니다"):
            res = dh.run_experiment(S, K, T, r, q, option=option, model=model, sigma=sigma, hp=hp,
                                    cost=cost_pct / 100, alpha=alpha, n_steps=n_steps, n_train=n_train,
                                    n_test=n_train, iters=iters, batch=min(4096, n_train), seed=seed,
                                    progress=progress, eval_model=eval_model, eval_sigma=sigma, eval_hp=eval_hp,
                                    eval_paths=eval_paths)
        bar.empty()
        st.session_state["dh_result"] = (key, res)

    saved = st.session_state.get("dh_result")
    if not saved:
        st.info("설정을 고른 뒤 '딥 헤징 학습 시작'을 누르세요.")
        return
    if saved[0] != key:
        st.warning("설정이 바뀌었습니다. 아래는 이전 설정의 결과이며, 새 설정으로 보려면 다시 학습하세요.")
    res = saved[1]
    _show_result(res)


def _show_result(res):
    s = res["settings"]
    tb = res["table"]
    prem = res["premium"]
    model_name = MODEL_NAME[s["model"]]
    em = s.get("eval_model", s["model"])
    where = f"{model_name} 시장에서 학습·평가" if em == s["model"] else f"{model_name} 시장에서 학습 → {MODEL_NAME[em]} 시장에서 평가"
    st.markdown(f"**결과** · {where} · {'콜' if s['option'] == 'call' else '풋'} 1개 매도 · "
                f"받은 프리미엄 {prem:.4f}({model_name} 가격) · 블랙-숄즈 델타의 변동성 {res['sig_ref'] * 100:.1f}%")

    a, b = tb["블랙-숄즈 델타"], tb["딥 헤징"]
    m1, m2, m3 = st.columns(3)
    m1.metric("최악 5% 평균 손익 (딥 헤징)", f"{b['최악 5% 평균 손익']:.3f}",
              f"{b['최악 5% 평균 손익'] - a['최악 5% 평균 손익']:+.3f} (BS 델타 대비)")
    m2.metric("평균 수수료 (딥 헤징)", f"{b['평균 수수료']:.3f}", f"{b['평균 수수료'] - a['평균 수수료']:+.3f}",
              delta_color="inverse")
    m3.metric("필요 프리미엄 (딥 헤징)", f"{b['필요 프리미엄']:.3f}",
              f"{b['필요 프리미엄'] - a['필요 프리미엄']:+.3f}", delta_color="inverse")

    rows = []
    for n in tb:
        v = tb[n]
        rows.append({"방법": n, "평균 손익": f"{v['평균 손익']:+.3f}", "손익 표준편차": f"{v['손익 표준편차']:.3f}",
                     "최악 5% 평균 손익": f"{v['최악 5% 평균 손익']:+.3f}", "평균 수수료": f"{v['평균 수수료']:.3f}",
                     "평균 거래량(주)": f"{v['평균 거래량(주)']:.2f}",
                     f"필요 프리미엄 (최악 {round((1 - s['alpha']) * 100)}%)": f"{v['필요 프리미엄']:.3f}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("손익은 프리미엄을 받고 옵션을 판 쪽의 만기 손익(0시점 가치)입니다. 필요 프리미엄은 "
               "최악 구간 평균 손실이 0이 되려면 받아야 하는 금액으로, 위험 기준이 엄격할수록 커집니다.")

    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        shown = ["블랙-숄즈 델타", "딥 헤징"]
        lo = min(np.quantile(res["pnl"][n], 0.002) for n in shown)
        hi = max(np.quantile(res["pnl"][n], 0.998) for n in shown)
        for n in shown:
            p = np.clip(res["pnl"][n], lo, hi)
            fig.add_trace(go.Histogram(x=p, name=n, opacity=0.55, nbinsx=70, marker_color=COLORS[n]))
        fig.update_layout(barmode="overlay")
        st.plotly_chart(_layout(fig, "만기 손익", "경로 수"))
        st.caption("헤지 안 함은 손익 폭이 너무 넓어 그래프에서 뺐습니다(표 참고). 양 끝 0.2%는 가장자리에 모았습니다."
                   + (" 이항 복제 델타는 표에만 넣었습니다." if "이항 복제 델타" in tb else ""))
    with right:
        t, S = res["t"], res["S"]
        k = len(t[:-1]) // 2
        n = min(2500, S.shape[0])
        x = S[:n, k]
        fig = go.Figure()
        fig.add_trace(go.Scattergl(x=x, y=res["delta_dh"][:n, k], mode="markers", name="딥 헤징",
                                   marker=dict(size=4, color=COLORS["딥 헤징"], opacity=0.45)))
        order = np.argsort(x)
        fig.add_trace(go.Scatter(x=x[order], y=res["delta_bs"][:n, k][order], mode="lines", name="블랙-숄즈 델타",
                                 line=dict(color=COLORS["블랙-숄즈 델타"], width=2)))
        if res.get("delta_bin") is not None:
            fig.add_trace(go.Scatter(x=x, y=res["delta_bin"][:n, k], mode="markers", name="이항 복제 델타 (정답)",
                                     marker=dict(size=7, color="#2ca02c", symbol="x")))
        st.plotly_chart(_layout(fig, f"{k}번째 재조정 시점의 주가", "보유 주식 수"))
        st.caption("같은 주가에서도 점이 위아래로 퍼지는 것은 어제 보유량과 변동성에 따라 오늘 결정이 달라지기 때문입니다. "
                   "수수료가 있으면 어제 보유량을 유지하려는 경향이 생깁니다.")

    st.markdown("**해석**")
    for line in dh.interpret(res):
        st.markdown(f"- {line}")

    with st.expander("학습 곡선"):
        h = np.asarray(res["history"])
        w = max(1, len(h) // 20)
        smooth = np.convolve(h, np.ones(w) / w, mode="valid")
        fig = go.Figure(go.Scatter(y=smooth, mode="lines", name="위험값(이동평균)"))
        st.plotly_chart(_layout(fig, "학습 반복", "학습 배치의 위험값 (낮을수록 좋음)", 300))
        st.caption("값은 프리미엄을 빼기 전 손실의 CVaR입니다. 곡선이 평평해지면 학습이 거의 끝난 것입니다.")
