"""가격 진단: 시장가와 블랙–숄즈 가격의 차이가 어디서 오는지, 어느 계약의 모형 값을 믿을 수 있는지.

계산은 볼 서피스 정밀 보정(vol_surface.calibrate_surface)의 결과를 그대로 쓴다.
같은 호가면 그 화면과 같은 보정 결과를 공유하므로 두 화면의 숫자가 어긋나지 않는다.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import norm

import vol_surface as vs

PARTS = ("변동성 수준", "스마일·스큐", "조기행사 가치", "남은 오차")
MONEYNESS_EDGES = (0.65, 0.75, 0.85, 0.95, 1.05, 1.15, 1.25, 1.35)
TRUST_LEVELS = ((1.0, "믿을 만함"), (2.0, "주의"), (np.inf, "믿기 어려움"))
WIDE_SPREAD = 0.03          # 호가 폭 절반이 IV로 3%p를 넘으면 모형이 맞는지 판단하기 어렵다
WIDE_LABEL = "판단 어려움(호가 넓음)"


def bs_vec(S, K, T, r, sigma, q, option):
    """배열판 블랙–숄즈 유럽형 가격(계약마다 σ와 콜·풋이 달라도 된다)."""
    S, K, T, r, sigma, q = np.broadcast_arrays(*(np.asarray(x, float) for x in (S, K, T, r, sigma, q)))
    is_call = np.broadcast_to(np.asarray(option), S.shape) == "call"
    sq = np.maximum(sigma, 1e-12) * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / sq
    d2 = d1 - sq
    call = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return np.where(is_call, call, call - S * np.exp(-q * T) + K * np.exp(-r * T))


def fit_heston_by_expiry(quotes, kappa=2.0):
    """만기마다 헤스톤(κ 고정, θ = v0; 실증 비교와 같은 방식)을 유럽형 환산 중간호가에 맞춘다.

    잔차는 (모형 가격 − 시장)/베가 ≈ IV 차이. 무차익 검사를 통과한 호가가 5개 이상이면 그것만 쓴다.
    반환: (heston_iv, heston_err 열이 붙은 표, 만기별 파라미터 표)
    """
    parts, params = [], []
    for e, g in quotes.groupby("만기", sort=False):
        g = g.copy()
        use = g[g["검사"] == "통과"] if "검사" in g and (g["검사"] == "통과").sum() >= 5 else g
        g["heston_iv"], g["heston_err"] = np.nan, np.nan
        if len(use) >= 4:
            S0, T, r, q = (float(use[c].iloc[0]) for c in ("S0", "T", "r", "q"))
            K, opt, target = use["K"].to_numpy(), use["권리"].to_numpy(), use["eu_mid"].to_numpy()
            vega = np.maximum(vs.bs_vega(S0, K, T, r, use["iv"].to_numpy(), q), 1e-6 * S0)
            atm = float(use.loc[use["k"].abs().idxmin(), "iv"])

            def resid(z):
                v0, xi, rho = z
                return (vs.heston_prices(S0, K, T, r, q, v0, kappa, v0, xi, rho, opt) - target) / vega

            best = None
            for x0 in ((atm**2, 0.8, -0.5), (atm**2, 2.0, -0.3)):
                try:
                    sol = least_squares(resid, x0, bounds=([1e-4, 0.01, -0.99], [4.0, 5.0, 0.99]), max_nfev=200)
                except (ValueError, FloatingPointError):
                    continue
                if np.isfinite(sol.cost) and (best is None or sol.cost < best.cost):
                    best = sol
            if best is not None:
                v0, xi, rho = best.x
                Kall, oall = g["K"].to_numpy(), g["권리"].to_numpy()
                pr = vs.heston_prices(S0, Kall, T, r, q, v0, kappa, v0, xi, rho, oall)
                g["heston_iv"] = vs.iv_vec(pr, S0, Kall, T, r, q, oall)
                g["heston_err"] = g["heston_iv"] - g["iv"]
                params.append({"만기": e, "남은 일수": float(g["days"].iloc[0]), "√v0 (%)": np.sqrt(v0) * 100,
                               "ξ": xi, "ρ": rho, "IV RMSE (%p)": float(np.sqrt(np.nanmean(g["heston_err"] ** 2)) * 100)})
        parts.append(g)
    out = pd.concat(parts, ignore_index=True) if parts else quotes.iloc[0:0]
    return out, pd.DataFrame(params)


def atm_vol(table):
    """만기마다 선도가격에 가장 가까운 계약의 (미국형 보정) IV."""
    idx = table.assign(_ak=table["k"].abs()).groupby("만기")["_ak"].idxmin()
    return table.loc[idx].set_index("만기")["iv"]


def decompose(table, sigma_hist):
    """시장 중간호가 − 과거 변동성 블랙–숄즈 = 변동성 수준 + 스마일·스큐 + 조기행사 가치 + 남은 오차.

    - 변동성 수준: 그 만기 등가격 IV로 바꿀 때의 차이 BS(σ_ATM) − BS(σ_과거)
    - 스마일·스큐: 헤스톤(전체 곡면 보정)이 설명하는 행사가별 차이 BS(σ_헤스톤) − BS(σ_ATM)
    - 조기행사 가치: 미국형 중간호가 − 유럽형 환산 가격(이항나무로 계산)
    - 남은 오차: 유럽형 환산 가격 − 헤스톤 가격. 호가 폭의 절반 안이면 '설명됨'으로 본다.
    네 항의 합은 정확히 시장가 − BS(σ_과거)이다.
    """
    t = table[np.isfinite(table["heston_iv"]) & np.isfinite(table["iv"])].copy()
    if t.empty:
        return t
    t["σ_ATM"] = t["만기"].map(atm_vol(t))
    args = [t[c].to_numpy() for c in ("S0", "K", "T", "r")]
    q, opt = t["q"].to_numpy(), t["권리"].to_numpy()
    bs_hist = bs_vec(*args, sigma_hist, q, opt)
    bs_atm = bs_vec(*args, t["σ_ATM"].to_numpy(), q, opt)
    bs_heston = bs_vec(*args, t["heston_iv"].to_numpy(), q, opt)
    eep = np.nan_to_num(t["eep"].to_numpy())
    t["BS(과거 σ)"] = bs_hist
    t["헤스톤 가격"] = bs_heston
    t[PARTS[0]] = bs_atm - bs_hist
    t[PARTS[1]] = bs_heston - bs_atm
    t[PARTS[2]] = eep
    t[PARTS[3]] = (t["mid"].to_numpy() - eep) - bs_heston
    t["시장 − BS(과거 σ)"] = t["mid"] - bs_hist
    t["호가 폭 절반"] = 0.5 * (t["ask"] - t["bid"])
    t["남은 오차 설명됨"] = t[PARTS[3]].abs() <= t["호가 폭 절반"]
    return t


def part_shares(dec):
    """네 항이 차이의 크기에서 차지하는 평균 비중(절댓값 기준, %)."""
    if dec.empty:
        return {p: float("nan") for p in PARTS}
    a = dec[list(PARTS)].abs()
    tot = a.sum(axis=1).replace(0, np.nan)
    return {p: float((a[p] / tot).mean() * 100) for p in PARTS}


def trust_label(ratio):
    for edge, label in TRUST_LEVELS:
        if ratio <= edge:
            return label
    return TRUST_LEVELS[-1][1]


def reliability_grid(table, edges=MONEYNESS_EDGES):
    """만기 × 머니니스(K/S) 칸마다 헤스톤 IV 오차 ÷ 호가 폭 절반(IV)의 중앙값.

    1 이하: 모형 값이 호가 범위 안 → 믿을 만함, 1–2: 주의, 2 초과: 믿기 어려움.
    """
    t = table[np.isfinite(table["heston_err"])].copy()
    t["비율"] = t["heston_err"].abs() / t["iv_half_spread"]
    t["호가폭"] = t["iv_half_spread"]
    labels = [f"{a:.2f}–{b:.2f}" for a, b in zip(edges[:-1], edges[1:])]
    t["구간"] = pd.cut(t["m"], bins=list(edges), labels=labels, include_lowest=True)
    t = t.dropna(subset=["구간"])
    with warnings.catch_warnings():               # 빈 칸의 중앙값 경고는 무시(빈 칸은 바로 아래에서 버린다)
        warnings.simplefilter("ignore", RuntimeWarning)
        g = _grid_stats(t)
    g = g[g["계약"] > 0]
    days = t.groupby("만기")["days"].first().sort_values()
    piv = {c: g.pivot(index="만기", columns="구간", values=c).reindex(index=days.index, columns=labels)
           for c in ("비율", "계약", "호가폭", "오차")}
    piv["계약"] = piv["계약"].fillna(0).astype(int)
    return piv, days


def _grid_stats(t):
    return (t.groupby(["만기", "구간"], observed=False)
            .agg(비율=("비율", "median"), 계약=("비율", "size"), 호가폭=("호가폭", "median"),
                 오차=("heston_err", lambda x: float(np.median(np.abs(x))) if len(x) else np.nan)).reset_index())


def grid_label(ratio, half_spread):
    if not np.isfinite(ratio):
        return ""
    if half_spread > WIDE_SPREAD:
        return WIDE_LABEL
    return trust_label(ratio)


def trust_counts(piv):
    """칸 수 기준으로 등급별 비율(%)."""
    labels = [grid_label(r, h) for r, h in zip(piv["비율"].to_numpy().ravel(), piv["호가폭"].to_numpy().ravel())]
    labels = [x for x in labels if x]
    names = [n for _, n in TRUST_LEVELS] + [WIDE_LABEL]
    return {n: (100 * labels.count(n) / len(labels) if labels else 0.0) for n in names}


def dividend_illusion(quotes, S0, T, r, q, width=0.35, steps=200):
    """한 만기의 콜·풋 모든 행사가에서 유럽형 공식 IV와 미국형 보정 IV를 함께 구한다.

    bias = 유럽형 공식 IV − 미국형 보정 IV(%p). 배당주는 내가격 콜, 무배당주는 내가격 풋에서 커진다.
    """
    x = quotes[["K", "권리", "매수호가", "매도호가"]].copy()
    for c in ("K", "매수호가", "매도호가"):
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x = x[np.isfinite(x[["K", "매수호가", "매도호가"]]).all(axis=1) & (x["매수호가"] > 0)
          & (x["매도호가"] >= x["매수호가"]) & x["K"].between(S0 * (1 - width), S0 * (1 + width))
          & x["권리"].isin(["call", "put"])].copy()
    if x.empty:
        return x
    x = x.sort_values(["권리", "K", "매도호가"]).drop_duplicates(["권리", "K"])
    mid = 0.5 * (x["매수호가"] + x["매도호가"]).to_numpy()
    K, opt = x["K"].to_numpy(), x["권리"].to_numpy()
    x["유럽형 공식 IV"] = vs.iv_vec(mid, S0, K, T, r, q, opt)
    iv_a, eep, _ = vs.de_americanize_vec(mid, S0, K, T, r, q, opt, steps=steps)
    x["미국형 보정 IV"] = iv_a
    x["조기행사 가치"] = eep
    x["착시 (%p)"] = (x["유럽형 공식 IV"] - x["미국형 보정 IV"]) * 100
    x["K/S"] = K / S0
    x["내가격"] = np.where(opt == "call", K < S0, K > S0)
    return x[np.isfinite(x["착시 (%p)"])].reset_index(drop=True)


def illusion_summary(ill, q):
    """착시가 가장 큰 쪽(콜/풋, 내가격 여부)과 크기, 그리고 한 줄 해설."""
    if ill.empty:
        return None
    g = ill.groupby(["권리", "내가격"])["착시 (%p)"].median()
    top = ill.loc[ill["착시 (%p)"].idxmax()]
    side = "콜" if top["권리"] == "call" else "풋"
    if q > 0.005 and (ill.loc[ill["권리"] == "call", "착시 (%p)"].max() >= ill.loc[ill["권리"] == "put", "착시 (%p)"].max()):
        why = (f"배당수익률 {q * 100:.2f}%라 배당 직전에 콜을 행사하는 편이 유리할 수 있어요. "
               "그 조기행사 가치가 콜 가격에 붙어 있는데 유럽형 공식은 이를 변동성으로 착각해요.")
    elif top["권리"] == "put":
        why = ("내가격 풋은 배당이 없어도 일찍 행사해 행사가를 먼저 받는 편이 유리할 수 있어요(금리만큼 이득). "
               "그 가치가 풋 가격에 붙어 있어 유럽형 공식 IV가 높게 나와요.")
    else:
        why = "조기행사 가치가 가격에 붙어 유럽형 공식 IV가 높게 나와요."
    return {"max": float(top["착시 (%p)"]), "side": side, "K": float(top["K"]), "K/S": float(top["K/S"]),
            "itm": bool(top["내가격"]), "by_group": {(r_, bool(i)): float(v) for (r_, i), v in g.items()},
            "why": why}
