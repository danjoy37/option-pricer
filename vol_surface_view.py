"""'③ 무엇을 믿나 → 볼 서피스 정밀 보정' 화면. 계산은 vol_surface.py에 있다."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import vol_surface as vs

FLAG_COLOR = {"통과": "#16a34a", "나비 위반": "#dc2626", "달력 위반": "#f97316", "나비·달력 위반": "#7f1d1d"}


@st.cache_data(show_spinner=False, max_entries=6)
def _run(items_key, items, american, x0):
    return vs.calibrate_surface(items, american=american, x0=dict(x0) if x0 else None)


def _items_key(items):
    out = []
    for e, d, S0, days, r, q in items:
        cols = [c for c in ("K", "권리", "매수호가", "매도호가") if c in d]
        out.append((str(e), round(float(S0), 6), float(days), round(float(r), 8), round(float(q), 8),
                    int(pd.util.hash_pandas_object(d[cols], index=False).sum())))
    return tuple(out)


def _apply_to_sidebar(p):
    st.session_state["h_link"] = False
    st.session_state["h_v0vol"] = float(np.sqrt(p["v0"]) * 100)
    st.session_state["h_thetavol"] = float(np.sqrt(p["theta"]) * 100)
    st.session_state["h_kappa"] = float(min(max(p["kappa"], 0.1), 10.0))
    st.session_state["h_xi"] = float(min(max(p["xi"], 0.01), 3.0))
    st.session_state["h_rho"] = float(min(max(p["rho"], -0.99), 0.99))
    st.session_state["vs_applied"] = True


def show_precise_surface(items, hp, source_label=""):
    st.subheader("볼 서피스 정밀 보정")
    st.markdown(
        "위 곡면은 호가마다 **유럽형 공식**으로 거꾸로 푼 IV를 이어 붙인 것입니다. 여기서는 네 단계를 거쳐 "
        "모형 비교에 쓸 수 있는 곡면을 만듭니다.\n"
        "1. **미국형 보정** — 미국 개별주식 옵션은 미국형이라 가격에 조기행사 가치가 들어 있습니다. "
        "이항나무로 그 가치를 계산해 빼고 IV를 다시 구합니다(배당주 콜·외가격 풋의 IV 부풀림 제거).\n"
        "2. **무차익 검사** — 행사가 방향(나비: 가격이 볼록해야 함)과 만기 방향(달력: 총분산 σ²T가 줄면 안 됨)을 "
        "호가 폭을 감안해 검사하고, 위반한 호가는 곡면 맞춤에서 뺍니다.\n"
        "3. **SVI 곡면** — 만기마다 매끄러운 SVI 곡선을 맞추되, 나비·달력 차익이 생기지 않게 제약합니다.\n"
        "4. **헤스톤 전체 보정** — 모든 만기의 호가에 헤스톤 파라미터 5개(v₀, κ, θ, ξ, ρ)를 한 번에 맞추고, "
        "행사가 셋 중 하나를 빼고 맞춘 뒤 그 계약으로 채점(홀드아웃)합니다.")
    if not items:
        st.info("옆의 '내재변동성 비교' 탭에서 미국 종목의 여러 만기 호가를 불러오거나 호가 CSV를 올리면, 여기서 바로 정밀 보정 결과가 나옵니다.")
        return
    n_exp = len(items)
    c1, c2 = st.columns([2, 1])
    american = c1.checkbox("미국형 보정 (조기행사 가치 제거)", value=True, key="vs_american",
                           help="지수 옵션처럼 유럽형인 상품이면 끄세요.")
    c2.caption(f"만기 {n_exp}개 · 호가 {sum(len(d) for _, d, *_ in items):,}개 {source_label}")
    key = (_items_key(items), american)
    try:
        # 호가를 불러오면 바로 계산한다(몇 초). 같은 호가면 저장해 둔 결과를 다시 쓴다.
        with st.spinner("볼 서피스 보정 중… 미국형 보정 IV → 무차익 검사 → SVI → 헤스톤 전체 보정"):
            res = _run(key, items, american, None)
    except (ValueError, ArithmeticError, RuntimeError) as exc:
        st.warning(f"정밀 보정을 하지 못했습니다: {exc}")
        return
    _show(res, hp)


def _show(res, hp_now):
    df, slices, h = res["quotes"], res["svi"], res["heston"]
    american = res["american"]
    n_bad = int((df["검사"] != "통과").sum())
    S0 = float(df["S0"].median())
    r0, q0 = float(df["r"].iloc[0]), float(df["q"].iloc[0])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("사용한 외가격 호가", f"{len(df):,}개", f"만기 {df['만기'].nunique()}개", delta_color="off")
    m2.metric("무차익 위반 호가", f"{n_bad}개", f"{n_bad / len(df) * 100:.1f}%", delta_color="off")
    if american:
        mb = df.loc[df["bias"].idxmax()]
        m3.metric("유럽형 역산의 최대 IV 부풀림", f"{mb['bias'] * 100:+.2f}%p",
                  f"{'콜' if mb['권리'] == 'call' else '풋'} K {mb['K']:,g} · {mb['days']:.0f}일", delta_color="off")
    else:
        m3.metric("미국형 보정", "끔", delta_color="off")
    if "rmse_holdout" in h:
        m4.metric("헤스톤 홀드아웃 오차 (RMSE)", f"{h['rmse_holdout'] * 100:.2f}%p",
                  f"호가 폭 안 {h['in_band_holdout'] * 100:.0f}%", delta_color="off")
    else:
        m4.metric("헤스톤 보정 오차 (RMSE)", f"{h['rmse_fit'] * 100:.2f}%p", delta_color="off")

    # ---- 3D ----
    a1, a2, a3 = st.columns(3)
    xaxis = a1.radio("가로축", ["머니니스 K/S", "표준화 머니니스 ln(K/F)/√T"], key="vs_axis",
                     help="표준화 머니니스로 보면 만기가 다른 스큐를 같은 눈금에서 비교할 수 있습니다.")
    show_svi = a2.checkbox("SVI 곡면 (시장)", value=True, key="vs_show_svi")
    show_h = a3.checkbox("헤스톤 곡면 (전체 보정)", value=True, key="vs_show_h")
    std = xaxis.startswith("표준화")
    days_grid = np.unique(np.r_[np.linspace(df["days"].min(), df["days"].max(), 24), df["days"].unique()])
    fig = go.Figure()
    if std:
        zg = np.linspace(-2.5, 1.5, 61)
        mono = lambda d_: np.exp(zg * math.sqrt(d_ / 365) + (r0 - q0) * d_ / 365)  # noqa: E731
        px_x = zg
    else:
        mg = np.linspace(max(df["m"].min(), 0.6), min(df["m"].max(), 1.4), 61)
        mono = lambda d_: mg  # noqa: E731
        px_x = mg
    if show_svi and slices:
        Z = np.vstack([vs.svi_iv_grid(slices, mono(d_), [d_], S0, r0, q0)[0] for d_ in days_grid])
        fig.add_trace(go.Surface(x=px_x, y=days_grid, z=Z * 100, colorscale="Blues", opacity=0.65, name="SVI 곡면",
                                 showlegend=True, showscale=False,
                                 hovertemplate="x=%{x:.3f}<br>%{y:.0f}일<br>SVI IV=%{z:.2f}%<extra></extra>"))
    if show_h:
        dg = np.unique(np.r_[np.linspace(df["days"].min(), df["days"].max(), 12), df["days"].unique()])
        Zh = np.vstack([vs.heston_iv_grid(h["params"], mono(d_), [d_], S0, r0, q0)[0] for d_ in dg])
        fig.add_trace(go.Surface(x=px_x, y=dg, z=Zh * 100, colorscale="Oranges", opacity=0.45, name="헤스톤 (전체 보정)",
                                 showlegend=True, showscale=False,
                                 hovertemplate="x=%{x:.3f}<br>%{y:.0f}일<br>헤스톤 IV=%{z:.2f}%<extra></extra>"))
    xpts = df["k"] / np.sqrt(df["T"]) if std else df["m"]
    for flag, g in df.assign(_x=xpts).groupby("검사"):
        fig.add_trace(go.Scatter3d(x=g["_x"], y=g["days"], z=g["iv"] * 100, mode="markers", name=f"시장 호가 · {flag}",
                                   marker=dict(size=3.5 if flag == "통과" else 6, color=FLAG_COLOR.get(flag, "#111")),
                                   customdata=np.stack([g["K"], g["iv_eu"] * 100, g["eep"]], axis=1),
                                   hovertemplate="K=%{customdata[0]:,.2f}<br>%{y:.0f}일<br>보정 IV=%{z:.2f}%"
                                                 "<br>유럽형 역산 IV=%{customdata[1]:.2f}%<br>조기행사 가치=%{customdata[2]:.4f}"
                                                 "<extra></extra>"))
    fig.update_layout(height=580, margin=dict(l=0, r=0, t=35, b=0), legend=dict(orientation="h", y=1),
                      scene=dict(xaxis_title="ln(K/F)/√T" if std else "K/S", yaxis_title="만기까지 일수",
                                 zaxis_title="내재변동성 (%)", camera=dict(eye=dict(x=-1.6, y=-1.6, z=0.8))))
    st.plotly_chart(fig)
    st.caption("점: " + ("미국형 보정 IV" if american else "유럽형 IV") + " (초록 = 무차익 검사 통과, 빨강·주황 = 위반). "
               "파란 면: 무차익 제약을 건 SVI 곡면(관측 범위 밖은 비움). 주황 면: 모든 만기에 한 번에 맞춘 헤스톤.")

    # ---- 만기 하나 자세히 ----
    exps = df.drop_duplicates("만기").sort_values("T")["만기"].tolist()
    pick = st.selectbox("만기 하나 자세히 보기", exps, key="vs_slice",
                        format_func=lambda e: f"{e} · {df.loc[df['만기'] == e, 'days'].iloc[0]:.0f}일")
    g = df[df["만기"] == pick].sort_values("K")
    sl = next((s for s in slices if s["만기"] == pick), None)
    fig = go.Figure()
    err = dict(type="data", symmetric=False, array=((g["iv_ask"] - g["iv"]) * 100).clip(lower=0).fillna(0),
               arrayminus=((g["iv"] - g["iv_bid"]) * 100).clip(lower=0).fillna(0), thickness=1, width=3, color="#9ca3af")
    fig.add_trace(go.Scatter(x=g["m"], y=g["iv"] * 100, mode="markers", name="미국형 보정 IV" if american else "시장 IV",
                             error_y=err, marker=dict(size=8, color=[FLAG_COLOR[f] for f in g["검사"]])))
    if american:
        fig.add_trace(go.Scatter(x=g["m"], y=g["iv_eu"] * 100, mode="markers", name="유럽형으로 역산한 IV (보정 전)",
                                 marker=dict(size=7, symbol="x", color="#6b7280")))
    mm = np.linspace(g["m"].min(), g["m"].max(), 80)
    T = float(g["T"].iloc[0])
    if sl:
        w = vs.svi_w(np.log(mm) - (r0 - q0) * T, *sl["params"])
        fig.add_trace(go.Scatter(x=mm, y=np.sqrt(np.maximum(w, 0) / T) * 100, mode="lines", name="SVI",
                                 line=dict(color="#2563eb", width=2)))
    hz = vs.heston_iv_grid(h["params"], mm, [g["days"].iloc[0]], S0, r0, q0)[0]
    fig.add_trace(go.Scatter(x=mm, y=hz * 100, mode="lines", name="헤스톤 (전체 보정)",
                             line=dict(color="#f97316", width=2, dash="dash")))
    fig.add_vline(x=1.0, line_dash="dot")
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="K/S", yaxis_title="내재변동성 (%)",
                      legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig)
    st.caption("회색 세로줄은 매수·매도호가로 구한 IV 범위입니다. × 표시와 점의 차이가 '유럽형 공식으로 풀었을 때의 착시'입니다.")

    # ---- 표 ----
    rows = []
    by_h = {b["만기"]: b for b in h["by_expiry"]}
    for e in exps:
        gg = df[df["만기"] == e]
        s_ = next((s for s in slices if s["만기"] == e), None)
        Tt = float(gg["T"].iloc[0])
        atm = math.sqrt(max(vs.svi_w(0.0, *s_["params"]), 0) / Tt) if s_ else float("nan")
        b = by_h.get(e, {})
        rows.append({"만기": e, "남은 일수": f"{gg['days'].iloc[0]:.0f}", "호가 수": len(gg),
                     "위반": int((gg["검사"] != "통과").sum()),
                     "ATM IV (SVI)": f"{atm * 100:.2f}%" if np.isfinite(atm) else "-",
                     "SVI 오차": f"{s_['info']['rmse'] * 100:.2f}%p" if s_ else "-",
                     "SVI 무차익": ("예" if (s_["info"]["butterfly_ok"] and s_["info"]["calendar_ok"]) else "아니오") if s_ else "-",
                     "헤스톤 오차": f"{b.get('헤스톤 IV RMSE (%p)', float('nan')):.2f}%p" if b else "-",
                     "헤스톤 호가 폭 안": f"{b.get('호가 폭 안 (%)', float('nan')):.0f}%" if b else "-",
                     "유럽형 최대 부풀림": f"{gg['bias'].max() * 100:+.2f}%p" if american else "-"})
    st.dataframe(pd.DataFrame(rows), hide_index=True)

    # ---- 헤스톤 파라미터 ----
    p = h["params"]
    fl, fr = h["feller"]
    st.markdown("**헤스톤 전체 곡면 보정 결과**")
    st.dataframe(pd.DataFrame([
        {"파라미터": "√v₀ (현재 변동성)", "보정값": f"{math.sqrt(p['v0']) * 100:.2f}%", "지금 사이드바": f"{math.sqrt(hp_now['v0']) * 100:.2f}%"},
        {"파라미터": "κ (평균회귀 속도)", "보정값": f"{p['kappa']:.3f}", "지금 사이드바": f"{hp_now['kappa']:.3f}"},
        {"파라미터": "√θ (장기 변동성)", "보정값": f"{math.sqrt(p['theta']) * 100:.2f}%", "지금 사이드바": f"{math.sqrt(hp_now['theta']) * 100:.2f}%"},
        {"파라미터": "ξ (변동성의 변동성)", "보정값": f"{p['xi']:.3f}", "지금 사이드바": f"{hp_now['xi']:.3f}"},
        {"파라미터": "ρ (주가·변동성 상관)", "보정값": f"{p['rho']:+.3f}", "지금 사이드바": f"{hp_now['rho']:+.3f}"},
        {"파라미터": "펠러 조건 2κθ > ξ²", "보정값": f"{fl:.3f} {'>' if fl > fr else '≤'} {fr:.3f} ({'충족' if fl > fr else '미충족'})",
         "지금 사이드바": "-"},
    ]), hide_index=True)
    st.button("이 헤스톤 값을 사이드바에 적용", on_click=_apply_to_sidebar, args=(p,), key="vs_apply",
              help="적용하면 다른 탭의 헤스톤 계산이 모두 이 값을 씁니다. 사이드바 범위를 넘는 κ·ξ는 범위 끝값으로 맞춥니다.")
    if st.session_state.pop("vs_applied", False):
        st.success("사이드바의 헤스톤 값을 바꿨습니다.")

    # ---- 해석 ----
    lines = []
    if american:
        top = df.loc[df["bias"].idxmax()]
        side = "배당 때문에 일찍 행사할 이유가 있는 콜" if top["권리"] == "call" else "금리 때문에 일찍 행사할 이유가 있는 풋"
        lines.append(f"유럽형 공식으로 풀면 IV가 가장 많이 부풀려지는 계약은 {top['days']:.0f}일 만기 "
                     f"{'콜' if top['권리'] == 'call' else '풋'} K {top['K']:,g}로, {top['bias'] * 100:+.2f}%p입니다({side}). "
                     f"전체 평균 부풀림은 {df['bias'].mean() * 100:+.2f}%p입니다.")
    if n_bad:
        lines.append(f"무차익 조건을 어긴 호가 {n_bad}개는 곡면 맞춤에서 뺐습니다. 대부분 거래가 적어 오래된 호가이거나 "
                     "호가 폭이 아주 넓은 날개 쪽 계약입니다.")
    else:
        lines.append("호가 폭을 감안하면 무차익 조건을 어긴 호가가 없습니다.")
    bys = sorted(h["by_expiry"], key=lambda b: -b["헤스톤 IV RMSE (%p)"])
    if bys:
        lines.append(f"헤스톤은 {bys[0]['남은 일수']:.0f}일 만기에서 가장 크게 벗어났습니다(오차 {bys[0]['헤스톤 IV RMSE (%p)']:.2f}%p). "
                     "헤스톤은 파라미터 5개로 모든 만기를 설명해야 해서, 보통 아주 짧은 만기의 가파른 스큐를 다 맞추지 못합니다. "
                     "SVI는 만기마다 따로 맞춘 곡선이라 더 잘 맞지만, 모형이 아니라 '매끄러운 시장 그림'입니다.")
    if "rmse_holdout" in h:
        lines.append(f"보정에 쓰지 않은 계약으로 채점한 헤스톤 오차는 {h['rmse_holdout'] * 100:.2f}%p이고, "
                     f"그중 {h['in_band_holdout'] * 100:.0f}%가 호가 폭 안에 들어왔습니다.")
    if fl <= fr:
        lines.append("보정한 파라미터는 펠러 조건을 만족하지 않습니다. 계산은 되지만 분산이 0에 닿을 수 있다는 뜻이라 해석에 주의하세요.")
    st.markdown("**해석**\n" + "\n".join(f"- {x}" for x in lines))
    with st.expander("계약별 숫자 보기"):
        show = df[["만기", "days", "권리", "K", "bid", "ask", "eep", "iv_eu", "iv", "검사"]].copy()
        if "table" in h:
            show = show.merge(h["table"][["만기", "K", "권리", "heston_iv"]], on=["만기", "K", "권리"], how="left")
        show = show.rename(columns={"days": "남은 일수", "bid": "매수", "ask": "매도", "eep": "조기행사 가치",
                                    "iv_eu": "유럽형 IV", "iv": "보정 IV", "heston_iv": "헤스톤 IV"})
        for c in ("유럽형 IV", "보정 IV", "헤스톤 IV"):
            if c in show:
                show[c] = show[c].map(lambda x: f"{x * 100:.2f}%" if np.isfinite(x) else "-")
        st.dataframe(show, hide_index=True)
