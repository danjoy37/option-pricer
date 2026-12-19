"""'② 왜 다른가 → 가격 진단' 화면. 계산은 price_diagnosis.py, 곡면 보정은 볼 서피스 화면과 같은 결과를 쓴다."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import price_diagnosis as pdg
import vol_surface_view as vsv

TRUST_COLOR = {"믿을 만함": "#16a34a", "주의": "#eab308", "믿기 어려움": "#dc2626", pdg.WIDE_LABEL: "#9ca3af"}
SIDE = {"call": "콜", "put": "풋"}


@st.cache_data(show_spinner=False, max_entries=6)
def _by_expiry(key, quotes):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return pdg.fit_heston_by_expiry(quotes)


@st.cache_data(show_spinner=False, max_entries=12)
def _illusion(key, expiry, quotes, S0, T, r, q):
    return pdg.dividend_illusion(quotes, S0, T, r, q)


def _fmt(x, d=2):
    return "-" if not np.isfinite(x) else f"{x:+,.{d}f}"


def show_price_diagnosis(items, sigma_hist, source_label=""):
    st.subheader("가격 진단")
    st.markdown(
        "시장 옵션 가격이 블랙–숄즈와 **왜, 얼마나** 다른지 나누어 보고, 어느 계약에서 모형을 **믿을 수 있는지** 표시합니다.\n"
        "1. **가격 차이 분해** — 시장가 − 블랙–숄즈(과거 변동성)를 변동성 수준, 스마일·스큐, 조기행사 가치, 남은 오차로 나눕니다.\n"
        "2. **배당주 IV 착시** — 유럽형 공식으로 구한 IV에 조기행사 가치가 섞여 부풀려진 정도를 봅니다.\n"
        "3. **모형 신뢰도 지도** — 만기 × 행사가 칸마다 헤스톤 오차가 호가 폭 안에 드는지 색으로 표시합니다.")
    if not items:
        st.info("'③ 무엇을 믿나 → 내재변동성 비교'에서 미국 종목의 **여러 만기 옵션 호가를 불러오거나** 저장한 호가 CSV를 올리면 "
                "여기서 바로 진단이 나옵니다.")
        return
    if not (sigma_hist and np.isfinite(sigma_hist) and sigma_hist > 0):
        st.warning("사이드바의 변동성 σ를 확인하세요.")
        return
    key = (vsv._items_key(items), True)
    try:
        with st.spinner("곡면 보정과 만기별 헤스톤 맞춤 중…"):
            res = vsv._run(key, items, True, None)
            table, params = _by_expiry(key, res["quotes"])
    except (ValueError, ArithmeticError, RuntimeError) as exc:
        st.warning(f"진단에 필요한 보정을 하지 못했습니다: {exc}")
        return
    S0 = float(items[0][2])
    st.caption(f"만기 {len(items)}개 {source_label} · 기준 주가 ${S0:,.2f} · 과거 변동성 {sigma_hist * 100:.1f}% · "
               "모든 가격은 1주당 USD, 미국형 보정 적용")

    _decomposition(table, sigma_hist)
    st.divider()
    _illusion_section(items, key)
    st.divider()
    _reliability(table, params, res)


# ---------------------------------------------------------------
# 1. 가격 차이 분해
# ---------------------------------------------------------------
def _decomposition(table, sigma_hist):
    st.markdown("#### 1. 가격 차이 분해")
    dec = pdg.decompose(table, sigma_hist)
    if dec.empty:
        st.info("분해할 수 있는 계약이 없습니다.")
        return
    shares = pdg.part_shares(dec)
    cols = st.columns(4)
    for c, p in zip(cols, pdg.PARTS):
        c.metric(f"{p} 비중", f"{shares[p]:.0f}%")
    st.caption(f"외가격 계약 {len(dec)}개 평균 · 차이의 크기(절댓값)에서 각 항이 차지하는 비중 · "
               f"남은 오차가 호가 폭 절반 안인 계약 {dec['남은 오차 설명됨'].mean() * 100:.0f}%")

    exps = list(dict.fromkeys(dec.sort_values("days")["만기"]))
    c1, c2 = st.columns(2)
    e = c1.selectbox("만기", exps, index=min(len(exps) - 1, len(exps) // 2), key="pd_dec_exp",
                     format_func=lambda x: f"{x} ({int(dec.loc[dec['만기'] == x, 'days'].iloc[0])}일)")
    sub = dec[dec["만기"] == e].sort_values("K")
    labels = [f"{SIDE[o]} {k:g}" for o, k in zip(sub["권리"], sub["K"])]
    near = int(np.argmin(np.abs(sub["K"].to_numpy() - 0.95 * S0_of(sub))))
    pick = c2.selectbox("계약", range(len(sub)), index=near, format_func=lambda i: labels[i], key=f"pd_dec_k_{e}")
    row = sub.iloc[pick]

    vals = [row["BS(과거 σ)"], *[row[p] for p in pdg.PARTS]]
    fig = go.Figure(go.Waterfall(
        x=["BS(과거 σ)", *pdg.PARTS, "시장 중간호가"],
        measure=["absolute", "relative", "relative", "relative", "relative", "total"],
        y=[*vals, 0], text=[f"{v:,.2f}" if i == 0 else f"{v:+,.2f}" for i, v in enumerate(vals)] + [f"{row['mid']:,.2f}"],
        textposition="outside", connector={"line": {"color": "#9ca3af"}},
        increasing={"marker": {"color": "#ef4444"}}, decreasing={"marker": {"color": "#3b82f6"}},
        totals={"marker": {"color": "#111827"}}))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="가격 (USD/주)", showlegend=False)
    st.plotly_chart(fig)
    st.markdown(_explain_row(row))
    with st.expander("이 만기의 모든 계약"):
        show = sub[["권리", "K", "mid", "BS(과거 σ)", *pdg.PARTS, "호가 폭 절반", "남은 오차 설명됨"]].copy()
        show["권리"] = show["권리"].map(SIDE)
        st.dataframe(show.rename(columns={"mid": "시장 중간호가"}).round(3), hide_index=True)
    st.caption("변동성 수준 = BS(그 만기 등가격 IV) − BS(과거 σ) · 스마일·스큐 = 만기별 헤스톤이 설명하는 행사가별 차이 · "
               "조기행사 가치 = 미국형 가격 − 유럽형 환산 가격(이항나무) · 남은 오차 = 유럽형 환산 가격 − 헤스톤. "
               "네 항을 더하면 정확히 시장가 − BS(과거 σ)입니다.")


def S0_of(df):
    return float(df["S0"].iloc[0])


def _explain_row(row):
    total = row["시장 − BS(과거 σ)"]
    parts = {p: row[p] for p in pdg.PARTS}
    big = max(parts, key=lambda p: abs(parts[p]))
    side = SIDE[row["권리"]]
    lines = [f"**{side} {row['K']:g}**: 시장가 {row['mid']:,.2f}달러는 과거 변동성 블랙–숄즈보다 "
             f"{abs(total):,.2f}달러 {'비쌉니다' if total > 0 else '쌉니다'}. 가장 큰 이유는 **{big}**({parts[big]:+,.2f})입니다."]
    if big == pdg.PARTS[0]:
        lines.append(f"시장이 이 만기에 매긴 등가격 변동성 {row['σ_ATM'] * 100:.1f}%가 과거 변동성과 달라서 생긴 차이로, "
                     "행사가와 상관없이 모든 계약에 공통입니다.")
    elif big == pdg.PARTS[1]:
        lines.append("같은 만기라도 행사가마다 시장 변동성이 다르다는 뜻이고(스마일·스큐), 헤스톤이 이 부분을 설명합니다.")
    elif big == pdg.PARTS[2]:
        lines.append("미국형이라 일찍 행사할 권리의 값이 가격에 붙어 있습니다. 유럽형 공식으로 IV를 구하면 이만큼 부풀려집니다.")
    if row["남은 오차 설명됨"]:
        lines.append(f"남은 오차 {row[pdg.PARTS[3]]:+,.2f}는 호가 폭 절반({row['호가 폭 절반']:,.2f}) 안이라 모형으로 설명된 것으로 봅니다.")
    else:
        lines.append(f"남은 오차 {row[pdg.PARTS[3]]:+,.2f}가 호가 폭 절반({row['호가 폭 절반']:,.2f})보다 커서, "
                     "헤스톤으로도 설명되지 않는 부분이 있습니다(유동성, 이벤트, 모형 한계).")
    return " ".join(lines)


# ---------------------------------------------------------------
# 2. 배당주 IV 착시
# ---------------------------------------------------------------
def _illusion_section(items, key):
    st.markdown("#### 2. 배당주 IV 착시")
    opts = {e: (d, S0, days, r, q) for e, d, S0, days, r, q in items if days >= 2}
    if not opts:
        st.info("남은 일수가 2일 이상인 만기가 없습니다.")
        return
    names = list(opts)
    e = st.selectbox("만기", names, index=min(len(names) - 1, len(names) // 2), key="pd_ill_exp",
                     format_func=lambda x: f"{x} ({int(opts[x][2])}일)")
    d, S0, days, r, q = opts[e]
    with st.spinner("콜·풋 전체 행사가의 조기행사 가치 계산 중…"):
        ill = _illusion(key, e, d, float(S0), days / 365, float(r), float(q))
    summ = pdg.illusion_summary(ill, q)
    if summ is None:
        st.info("양쪽 호가가 있는 계약이 없습니다.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("배당수익률", f"{q * 100:.2f}%")
    c2.metric("가장 큰 착시", f"{summ['max']:+.2f}%p", f"{summ['side']} {summ['K']:g} ({'내가격' if summ['itm'] else '외가격'})",
              delta_color="off")
    grp = summ["by_group"]
    c3.metric("내가격 콜 / 내가격 풋 중앙값", f"{grp.get(('call', True), 0):+.2f} / {grp.get(('put', True), 0):+.2f}%p")
    fig = go.Figure()
    for right, color in (("call", "#ef4444"), ("put", "#3b82f6")):
        s = ill[ill["권리"] == right].sort_values("K")
        if s.empty:
            continue
        fig.add_scatter(x=s["K/S"], y=s["유럽형 공식 IV"] * 100, mode="lines+markers", name=f"{SIDE[right]} · 유럽형 공식",
                        line=dict(color=color, dash="dot"), marker=dict(size=5))
        fig.add_scatter(x=s["K/S"], y=s["미국형 보정 IV"] * 100, mode="lines+markers", name=f"{SIDE[right]} · 미국형 보정",
                        line=dict(color=color), marker=dict(size=5))
    fig.add_vline(x=1.0, line_dash="dash", line_color="gray")
    fig.update_layout(height=400, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="행사가 / 주가 (K/S)",
                      yaxis_title="내재변동성 (%)", legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
                      hovermode="x unified")
    st.plotly_chart(fig)
    st.markdown(f"점선(유럽형 공식)과 실선(미국형 보정)의 간격이 착시입니다. {summ['why']} "
                "이 착시를 그대로 두면 '이 옵션은 변동성이 비싸다'거나 '스큐가 가파르다'고 잘못 읽게 됩니다. "
                "사이트의 스마일·실증 비교·볼 서피스 화면은 미국형 보정을 기본으로 켜 두었습니다.")


# ---------------------------------------------------------------
# 3. 모형 신뢰도 지도
# ---------------------------------------------------------------
def _reliability(table, params, res):
    st.markdown("#### 3. 모형 신뢰도 지도")
    mode = st.radio("헤스톤 맞춤 방식", ["만기마다 따로 (실증 비교 방식)", "한 세트로 모든 만기 (볼 서피스 방식)"],
                    horizontal=True, key="pd_rel_mode")
    src = table if mode.startswith("만기마다") else res["heston"]["table"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        piv, days = pdg.reliability_grid(src)
    if piv["비율"].isna().all().all():
        st.info("지도를 그릴 계약이 없습니다.")
        return
    order = list(TRUST_COLOR)
    lab = np.vectorize(pdg.grid_label)(piv["비율"].to_numpy(float), piv["호가폭"].to_numpy(float))
    code = np.where(lab == "", np.nan, np.vectorize(lambda x: order.index(x) if x in order else np.nan)(lab))
    ylabels = [f"{e} ({int(days[e])}일)" for e in piv["비율"].index]
    hover = np.empty(lab.shape, dtype=object)
    for i in range(lab.shape[0]):
        for j in range(lab.shape[1]):
            r_, n_ = piv["비율"].iat[i, j], piv["계약"].iat[i, j]
            hover[i, j] = ("" if not np.isfinite(r_) else
                           f"{lab[i, j]}<br>오차/호가폭 {r_:.2f}<br>헤스톤 IV 오차 {piv['오차'].iat[i, j] * 100:.2f}%p"
                           f"<br>호가 폭 절반 {piv['호가폭'].iat[i, j] * 100:.2f}%p<br>계약 {n_}개")
    text = np.where(np.isfinite(piv["비율"].to_numpy(float)), np.char.mod("%.1f", np.nan_to_num(piv["비율"].to_numpy(float))), "")
    n = len(order)
    scale = []
    for i, name in enumerate(order):
        scale += [[i / n, TRUST_COLOR[name]], [(i + 1) / n, TRUST_COLOR[name]]]
    fig = go.Figure(go.Heatmap(z=code, x=list(piv["비율"].columns), y=ylabels, zmin=-0.5, zmax=n - 0.5,
                               colorscale=scale, showscale=False, text=text, texttemplate="%{text}",
                               customdata=hover, hovertemplate="%{y} · K/S %{x}<br>%{customdata}<extra></extra>",
                               xgap=2, ygap=2))
    fig.update_layout(height=80 + 42 * len(ylabels), margin=dict(l=10, r=10, t=30, b=10),
                      xaxis_title="행사가 / 주가 (K/S)", yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig)
    share = pdg.trust_counts(piv)
    cols = st.columns(4)
    for c, name in zip(cols, order):
        c.markdown(f"<span style='color:{TRUST_COLOR[name]}'>■</span> **{name}** {share[name]:.0f}%",
                   unsafe_allow_html=True)
    st.caption("칸 숫자 = 헤스톤 IV 오차 ÷ 호가 폭 절반(IV) 중앙값. 1 이하면 모형 값이 매수·매도호가 사이, 1–2는 주의, "
               f"2 초과는 믿기 어려움. 호가 폭 절반이 {pdg.WIDE_SPREAD * 100:.0f}%p를 넘으면 호가가 너무 넓어 "
               "모형이 맞는지 판단할 수 없으므로 회색으로 둡니다.")
    st.markdown(_explain_grid(piv, days, lab, mode))
    if mode.startswith("만기마다") and not params.empty:
        with st.expander("만기별 헤스톤 파라미터 (κ = 2, θ = v0)"):
            st.dataframe(params.round(3), hide_index=True)


def _explain_grid(piv, days, lab, mode):
    rows = list(piv["비율"].index)
    good = [e for i, e in enumerate(rows) if (lab[i] == "믿을 만함").sum() >= max(1, 0.6 * (lab[i] != "").sum())]
    bad = [e for i, e in enumerate(rows) if (lab[i] == "믿기 어려움").sum() >= max(1, 0.5 * (lab[i] != "").sum())]
    wide = [e for i, e in enumerate(rows) if (lab[i] == pdg.WIDE_LABEL).sum() >= max(1, 0.6 * (lab[i] != "").sum())]
    out = []
    if good:
        out.append(f"**믿을 만한 만기**: {', '.join(f'{int(days[e])}일' for e in good)}.")
    if bad:
        out.append(f"**믿기 어려운 만기**: {', '.join(f'{int(days[e])}일' for e in bad)}. "
                   "짧은 만기는 실적 발표 같은 사건과 급한 스마일 때문에 헤스톤이 잘 맞지 않는 경우가 많습니다.")
    if wide:
        out.append(f"**호가가 넓어 판단이 어려운 만기**: {', '.join(f'{int(days[e])}일' for e in wide)}. "
                   "모형이 맞아서가 아니라 호가가 넓어 틀렸다고 말할 수 없는 것입니다.")
    if mode.startswith("한 세트"):
        out.append("한 세트로 모든 만기를 맞추면 만기마다 따로 맞출 때보다 빨간 칸이 늘어납니다. "
                   "모형 하나로 곡면 전체를 설명하기 어렵다는 뜻입니다.")
    return " ".join(out) if out else "칸마다 등급이 섞여 있어 만기별로 뚜렷한 차이는 없습니다."
