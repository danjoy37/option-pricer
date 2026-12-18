"""
볼 서피스 정밀 보정
===================
1. 미국형 보정 (de-Americanization)
   미국 개별주식 옵션은 미국형이라, 시장가격에는 조기행사 가치(EEP)가 들어 있다.
   유럽형 공식으로 바로 역산하면 배당주 콜·금리가 있는 풋의 IV가 부풀려진다.
   여기서는 σ_A = IV_유럽(시장가 − EEP(σ_A)) 를 반복해서 푼다. EEP는 같은 이항나무의
   (미국형 − 유럽형) 차이로 구해, 나무의 이산화 오차가 서로 상쇄되게 한다(제어변수).
   결과로 '유럽형 환산 가격' = BS(σ_A) 를 얻으며, 유럽형 모형(헤스톤 등)은 이 가격에 맞춘다.
2. 무차익 검사
   - 나비(행사가 방향): 유럽형 환산 콜 가격이 행사가에 대해 감소·볼록해야 한다.
   - 달력(만기 방향): 같은 로그 머니니스 k = ln(K/F)에서 총분산 w = σ²T가 만기와 함께 줄면 안 된다.
   호가 폭 안의 차이는 위반으로 보지 않는다.
3. SVI 맞춤 (Gatheral raw SVI)
   w(k) = a + b(ρ(k−m) + √((k−m)² + s²)), 만기마다 맞추되
   나비 차익(밀도 g(k) ≥ 0)과 앞 만기와의 달력 차익(w가 줄지 않음)을 벌점으로 막는다.
   만기 사이는 같은 k에서 총분산을 만기에 대해 선형 보간한다(달력 무차익 유지).
4. 헤스톤 전체 곡면 보정
   모든 만기의 외가격 호가에 5개 파라미터(v₀, κ, θ, ξ, ρ)를 한 번에 맞춘다.
   만기마다 특성함수를 한 번만 계산하는 벡터화 가격 함수를 써서 빠르게 반복한다.
   만기마다 행사가 셋 중 하나를 빼고 맞춘 뒤 그 계약으로 채점(홀드아웃)한 결과도 함께 낸다.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import norm

from models import _crr_params, bs_price, heston_cf, implied_vol


# ---------------------------------------------------------------
# 0. 보조
# ---------------------------------------------------------------
def bs_vega(S, K, T, r, sigma, q=0.0):
    sigma = np.maximum(sigma, 1e-8)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)


def forward(S, T, r, q):
    return S * math.exp((r - q) * T)


def iv_vec(price, S, K, T, r, q, option, lo=1e-4, hi=5.0, n_iter=60):
    """여러 계약의 블랙-숄즈 내재변동성을 한 번에 (이분법, 배열 연산). 범위 밖이면 nan."""
    price, S, K, T, r, q = np.broadcast_arrays(*(np.asarray(x, float) for x in (price, S, K, T, r, q)))
    opt = np.broadcast_to(np.asarray(option), price.shape)
    is_call = opt == "call"

    def bs(sig):
        sig = np.maximum(sig, 1e-12)
        sq = sig * np.sqrt(T)
        d1 = (np.log(S / K) + (r - q + 0.5 * sig**2) * T) / sq
        d2 = d1 - sq
        c = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        return np.where(is_call, c, c - S * np.exp(-q * T) + K * np.exp(-r * T))

    a, b = np.full(price.shape, lo), np.full(price.shape, hi)
    ok = np.isfinite(price) & (price >= bs(a)) & (price <= bs(b)) & (T > 0)
    for _ in range(n_iter):
        m = 0.5 * (a + b)
        up = bs(m) < price
        a, b = np.where(up, m, a), np.where(up, b, m)
    return np.where(ok, 0.5 * (a + b), np.nan)


def eep_vec(S, K, T, r, q, sigma, option, steps=200):
    """여러 계약의 조기행사 가치를 한 번에: 계약마다 자기 σ·만기의 CRR 나무를 배열로 쌓아 거꾸로 푼다.

    같은 나무의 (미국형 − 유럽형)이라 이산화 오차가 상쇄되고, 이웃한 단계 수 두 개를 평균해 진동을 줄인다.
    """
    S, K, T, r, q, sigma = np.broadcast_arrays(*(np.asarray(x, float) for x in (S, K, T, r, q, sigma)))
    opt = np.broadcast_to(np.asarray(option), S.shape)
    is_call = opt == "call"
    need = np.isfinite(sigma) & (sigma > 0) & ((is_call & (q > 0)) | (~is_call & (r > 0)))
    out = np.zeros(S.shape)
    if not need.any():
        return out
    Sx, Kx, Tx, rx, qx, sx, cx = (a[need] for a in (S, K, T, r, q, sigma, is_call))
    sgn = np.where(cx, 1.0, -1.0)[:, None]
    acc = np.zeros(Sx.shape)
    for n in (steps, steps + 1):
        dt = Tx / n
        lnu = sx * np.sqrt(dt)
        u, d = np.exp(lnu), np.exp(-lnu)
        p = ((np.exp((rx - qx) * dt) - d) / (u - d))[:, None]
        disc = np.exp(-rx * dt)[:, None]
        j = np.arange(n + 1)[None, :]
        pow2 = np.exp(2 * lnu[:, None] * j)                         # u^(2j)
        ST = Sx[:, None] * np.exp(-n * lnu)[:, None] * pow2
        ve = np.maximum(sgn * (ST - Kx[:, None]), 0.0)
        va = ve.copy()
        for i in range(n - 1, -1, -1):
            ve = disc * (p * ve[:, 1:] + (1 - p) * ve[:, :-1])
            va = disc * (p * va[:, 1:] + (1 - p) * va[:, :-1])
            Si = Sx[:, None] * np.exp(-i * lnu)[:, None] * pow2[:, : i + 1]
            va = np.maximum(va, sgn * (Si - Kx[:, None]))
        acc += va[:, 0] - ve[:, 0]
    out[need] = np.maximum(acc / 2, 0.0)
    return out


def de_americanize_vec(price, S, K, T, r, q, option, steps=200, tol=1e-6, max_iter=8):
    """de_americanize 의 배열판: (σ_A, 조기행사 가치, 유럽형 환산 가격)."""
    price = np.asarray(price, float)
    sig = iv_vec(price, S, K, T, r, q, option)
    sig0 = np.where(np.isfinite(sig), sig, 0.3)
    eep = np.zeros(price.shape)
    for _ in range(max_iter):
        eep = eep_vec(S, K, T, r, q, sig0, option, steps)
        new = iv_vec(price - eep, S, K, T, r, q, option)
        done = np.nanmax(np.abs(np.where(np.isfinite(new), new - sig0, 0.0))) if new.size else 0.0
        sig0 = np.where(np.isfinite(new), new, sig0)
        sig = new
        if done < tol:
            break
    bad = ~np.isfinite(sig)
    return np.where(bad, np.nan, sig), np.where(bad, np.nan, eep), np.where(bad, np.nan, price - eep)


def _tree_pair(S, K, T, r, sigma, q, option, steps):
    """같은 CRR 나무로 미국형·유럽형 가격을 한 번에 계산 (제어변수용)."""
    _, u, d, p, disc = _crr_params(T, r, sigma, q, steps)
    j = np.arange(steps + 1)
    ST = S * u**j * d ** (steps - j)
    pay = np.maximum(ST - K, 0.0) if option == "call" else np.maximum(K - ST, 0.0)
    ve, va = pay.copy(), pay.copy()
    for i in range(steps - 1, -1, -1):
        ve = disc * (p * ve[1:] + (1 - p) * ve[:-1])
        va = disc * (p * va[1:] + (1 - p) * va[:-1])
        Si = S * u ** np.arange(i + 1) * d ** (i - np.arange(i + 1))
        ex = np.maximum(Si - K, 0.0) if option == "call" else np.maximum(K - Si, 0.0)
        va = np.maximum(va, ex)
    return float(va[0]), float(ve[0])


def early_exercise_premium(S, K, T, r, sigma, q, option, steps=300):
    """조기행사 가치 = 미국형 − 유럽형 (같은 나무, 이웃한 단계 수 두 개의 평균으로 진동 완화)."""
    if option == "call" and q <= 0:
        return 0.0                    # 무배당 콜은 조기행사하지 않음
    if option == "put" and r <= 0:
        return 0.0
    e = 0.0
    for n in (steps, steps + 1):
        a, b = _tree_pair(S, K, T, r, sigma, q, option, n)
        e += a - b
    return max(e / 2, 0.0)


def de_americanize(price, S, K, T, r, q, option, steps=300, tol=1e-6, max_iter=12):
    """미국형 시장가격 → (미국형 내재변동성 σ_A, 조기행사 가치, 유럽형 환산 가격).

    σ_A 를 모르면 EEP(σ_A)도 모르므로, σ ← IV_유럽(가격 − EEP(σ)) 를 고정점 반복한다.
    EEP는 σ에 천천히 반응해서 보통 2~4번이면 수렴한다. 풀 수 없으면 (nan, nan, nan).
    """
    if not (np.isfinite(price) and price > 0 and T > 0):
        return float("nan"), float("nan"), float("nan")
    intrinsic = max(S - K, 0.0) if option == "call" else max(K - S, 0.0)
    if price < intrinsic - 1e-12:
        return float("nan"), float("nan"), float("nan")
    sig = implied_vol(price, S, K, T, r, q, option)
    if not np.isfinite(sig):
        sig = 0.3
    eep = 0.0
    for _ in range(max_iter):
        eep = early_exercise_premium(S, K, T, r, sig, q, option, steps)
        target = price - eep
        new = implied_vol(target, S, K, T, r, q, option) if target > 0 else float("nan")
        if not np.isfinite(new):
            return float("nan"), float("nan"), float("nan")
        if abs(new - sig) < tol:
            sig = new
            break
        sig = new
    return float(sig), float(eep), float(price - eep)


# ---------------------------------------------------------------
# 1. 호가 정리
# ---------------------------------------------------------------
def prepare_quotes(items, width=0.35, min_days=2, otm_only=True, american=True, steps=200, progress=None):
    """만기별 호가 → 계산용 표.

    items: [(만기, 호가표(K, 권리, 매수호가, 매도호가), S0, 남은 일수, r, q), ...]
    외가격 원칙(주가 아래는 풋, 위는 콜)으로 고르고, 매수·중간·매도 가격 각각의 IV를 구한다.
    american=True면 미국형 보정 IV(σ_A)와 유럽형 환산 가격을, 아니면 유럽형 IV를 그대로 쓴다.
    모든 계약을 배열로 한 번에 계산한다.
    """
    parts = []
    for e, d, S0, days, r, q in items:
        if days < min_days or d is None or len(d) == 0:
            continue
        x = d[["K", "권리", "매수호가", "매도호가"]].copy()
        for c in ("K", "매수호가", "매도호가"):
            x[c] = pd.to_numeric(x[c], errors="coerce")
        x = x[np.isfinite(x[["K", "매수호가", "매도호가"]]).all(axis=1) & (x["매수호가"] > 0)
              & (x["매도호가"] >= x["매수호가"]) & (x["K"] > S0 * (1 - width)) & (x["K"] < S0 * (1 + width))]
        if otm_only:
            x = x[((x["권리"] == "put") & (x["K"] < S0)) | ((x["권리"] == "call") & (x["K"] >= S0))]
        x = x.sort_values(["K", "권리"]).drop_duplicates("K")
        if x.empty:
            continue
        T = days / 365.0
        x = x.assign(만기=e, days=float(days), T=T, S0=float(S0), r=float(r), q=float(q), F=forward(S0, T, r, q))
        parts.append(x)
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True).rename(columns={"매수호가": "bid", "매도호가": "ask"})
    df["mid"] = 0.5 * (df["bid"] + df["ask"])
    A = [df[c].to_numpy() for c in ("S0", "K", "T", "r", "q")]
    opt = df["권리"].to_numpy()
    if progress:
        progress(0.1)
    df["iv_eu"] = iv_vec(df["mid"].to_numpy(), *A, opt)
    if american:
        iv_m, eep, eu_mid = de_americanize_vec(df["mid"].to_numpy(), *A, opt, steps=steps)
    else:
        iv_m, eep, eu_mid = df["iv_eu"].to_numpy(), np.zeros(len(df)), df["mid"].to_numpy()
    if progress:
        progress(0.9)
    e_ = np.nan_to_num(eep)
    df["iv"], df["eep"], df["eu_mid"] = iv_m, eep, eu_mid
    # 매수·매도호가의 조기행사 가치는 중간호가의 값과 거의 같으므로 그대로 빼서 역산한다
    df["iv_bid"] = iv_vec(df["bid"].to_numpy() - e_, *A, opt)
    df["iv_ask"] = iv_vec(df["ask"].to_numpy() - e_, *A, opt)
    df = df[np.isfinite(df["iv"])].copy()
    if df.empty:
        return df
    df["k"] = np.log(df["K"] / df["F"])
    df["m"] = df["K"] / df["S0"]
    df["w"] = df["iv"] ** 2 * df["T"]
    half = 0.5 * (df["iv_ask"] - df["iv_bid"])
    df["iv_half_spread"] = half.where(np.isfinite(half) & (half > 0), np.nan)
    med = df.groupby("만기")["iv_half_spread"].transform("median")
    df["iv_half_spread"] = df["iv_half_spread"].fillna(med).fillna(0.01).clip(lower=0.001)
    df["bias"] = df["iv_eu"] - df["iv"]                      # 유럽형으로 역산했을 때 부풀려진 정도
    df["vega"] = bs_vega(df["S0"].values, df["K"].values, df["T"].values, df["r"].values, df["iv"].values,
                         df["q"].values)
    return df.sort_values(["T", "K"]).reset_index(drop=True)


# ---------------------------------------------------------------
# 2. 무차익 검사
# ---------------------------------------------------------------
def euro_call_equiv(row_price, right, S, K, T, r, q):
    """유럽형 환산 가격을 콜로 통일 (풋은 풋콜패리티)."""
    if right == "call":
        return row_price
    return row_price + S * math.exp(-q * T) - K * math.exp(-r * T)


def arbitrage_flags(df):
    """각 호가에 나비·달력 차익 위반 여부를 표시한다. 호가 폭 안의 차이는 허용."""
    df = df.copy()
    df["나비 위반"] = False
    df["달력 위반"] = False
    for e, g in df.groupby("만기", sort=False):
        g = g.sort_values("K")
        if len(g) < 3:
            continue
        S, T, r, q = g["S0"].iloc[0], g["T"].iloc[0], g["r"].iloc[0], g["q"].iloc[0]
        C = np.array([euro_call_equiv(p, o, S, k, T, r, q) for p, o, k in zip(g["eu_mid"], g["권리"], g["K"])])
        tol = 0.5 * (g["ask"] - g["bid"]).to_numpy()
        K = g["K"].to_numpy()
        slope = np.diff(C) / np.diff(K)
        disc = math.exp(-r * T)
        bad = np.zeros(len(g), bool)
        # 단조성: 콜 가격은 행사가가 오르면 줄어야 하고, 기울기는 −e^{−rT}보다 가파를 수 없다
        for i in range(len(slope)):
            t = (tol[i] + tol[i + 1]) / (K[i + 1] - K[i])
            if slope[i] > t or slope[i] < -disc - t:
                bad[i] = bad[i + 1] = True
        # 볼록성: 기울기가 행사가와 함께 커져야 한다
        for i in range(1, len(K) - 1):
            t = (tol[i - 1] + 2 * tol[i] + tol[i + 1]) / min(K[i] - K[i - 1], K[i + 1] - K[i])
            if slope[i] - slope[i - 1] < -t:
                bad[i] = True
        df.loc[g.index[bad], "나비 위반"] = True
    exps = df.drop_duplicates("만기").sort_values("T")["만기"].tolist()
    for a, b in zip(exps[:-1], exps[1:]):
        ga, gb = df[df["만기"] == a].sort_values("k"), df[df["만기"] == b]
        if len(ga) < 2:
            continue
        wa = np.interp(gb["k"], ga["k"], ga["w"], left=np.nan, right=np.nan)
        tol = 2 * gb["iv"] * gb["T"] * gb["iv_half_spread"] + 2 * np.interp(gb["k"], ga["k"], ga["iv"] * ga["T"] *
                                                                            ga["iv_half_spread"])
        viol = np.isfinite(wa) & (gb["w"].to_numpy() < wa - tol.to_numpy())
        df.loc[gb.index[viol], "달력 위반"] = True
    df["검사"] = np.where(df["나비 위반"] & df["달력 위반"], "나비·달력 위반",
                        np.where(df["나비 위반"], "나비 위반", np.where(df["달력 위반"], "달력 위반", "통과")))
    return df


# ---------------------------------------------------------------
# 3. SVI
# ---------------------------------------------------------------
def svi_w(k, a, b, rho, m, s):
    x = k - m
    return a + b * (rho * x + np.sqrt(x * x + s * s))


def svi_g(k, a, b, rho, m, s):
    """나비 차익이 없으려면 g(k) ≥ 0 (Gatheral–Jacquier 2014)."""
    x = k - m
    rt = np.sqrt(x * x + s * s)
    w = a + b * (rho * x + rt)
    w1 = b * (rho + x / rt)
    w2 = b * s * s / rt**3
    w = np.maximum(w, 1e-12)
    return (1 - k * w1 / (2 * w)) ** 2 - w1**2 / 4 * (1 / w + 0.25) + w2 / 2


def fit_svi(k, iv, T, weight, prev=None, k_grid=None):
    """한 만기의 SVI 맞춤. prev: 앞 만기의 SVI 파라미터(달력 차익 벌점용). 반환 (params, info)."""
    k, iv, weight = map(np.asarray, (k, iv, weight))
    w_mkt = iv**2 * T
    if k_grid is None:
        k_grid = np.linspace(min(k.min(), -0.3) - 0.3, max(k.max(), 0.3) + 0.3, 61)
    wmax = float(w_mkt.max())
    lo = [-wmax, 1e-6, -0.999, k.min() - 1.0, 1e-4]
    hi = [2 * wmax, 2.0, 0.999, k.max() + 1.0, 2.0]
    w_prev = svi_w(k_grid, *prev) if prev is not None else None
    sw = weight / weight.mean()

    def resid(p):
        a, b, rho, m, s = p
        wm = svi_w(k, *p)
        r_fit = (np.sqrt(np.maximum(wm, 1e-12) / T) - iv) * sw
        g = svi_g(k_grid, *p)
        pen = [np.minimum(g, 0.0) * 10.0, np.minimum(svi_w(k_grid, *p), 0.0) * 100.0 / T,
               [max(b * (1 + abs(rho)) - 2.0, 0.0) * 10.0]]
        if w_prev is not None:
            pen.append(np.minimum(svi_w(k_grid, *p) - w_prev, 0.0) * 50.0 / T)
        return np.concatenate([r_fit, *[np.atleast_1d(x) for x in pen]])

    atm = float(np.interp(0.0, np.sort(k), w_mkt[np.argsort(k)]))
    starts = [[atm * 0.5, 0.1, -0.5, 0.0, 0.1], [atm * 0.8, 0.05, -0.3, 0.05, 0.2], [atm * 0.3, 0.2, -0.7, -0.05, 0.05]]
    best = None
    for z0 in starts:
        z0 = np.clip(z0, lo, hi)
        try:
            r = least_squares(resid, z0, bounds=(lo, hi), max_nfev=400)
        except Exception:  # noqa: BLE001
            continue
        if best is None or r.cost < best.cost:
            best = r
    p = best.x
    wm = svi_w(k, *p)
    fit_iv = np.sqrt(np.maximum(wm, 0) / T)
    g = svi_g(k_grid, *p)
    info = {"rmse": float(np.sqrt(np.mean((fit_iv - iv) ** 2))), "g_min": float(g.min()),
            "butterfly_ok": bool(g.min() >= -1e-6),
            "calendar_ok": bool(prev is None or (svi_w(k_grid, *p) >= w_prev - 1e-8).all())}
    return tuple(float(x) for x in p), info


def fit_svi_surface(df):
    """만기 순서대로 SVI를 맞춘다 (앞 만기보다 총분산이 줄지 않게). 반환: [{만기, T, params, info, ...}]"""
    out, prev = [], None
    k_grid = np.linspace(min(df["k"].min(), -0.3) - 0.3, max(df["k"].max(), 0.3) + 0.3, 61)
    for e, g in df.groupby("만기", sort=False):
        g = g.sort_values("k")
        if len(g) < 5:
            continue
        T = float(g["T"].iloc[0])
        wt = 1.0 / np.maximum(g["iv_half_spread"].to_numpy(), 0.002)
        p, info = fit_svi(g["k"].to_numpy(), g["iv"].to_numpy(), T, wt, prev, k_grid)
        out.append({"만기": e, "T": T, "days": float(g["days"].iloc[0]), "params": p, "info": info,
                    "S0": float(g["S0"].iloc[0]), "r": float(g["r"].iloc[0]), "q": float(g["q"].iloc[0]),
                    "k_min": float(g["k"].min()), "k_max": float(g["k"].max()), "n": len(g)})
        prev = p
    return out


def svi_total_variance(slices, k, T):
    """만기 T, 로그 머니니스 k에서의 총분산 (같은 k에서 만기 방향으로 선형 보간)."""
    Ts = np.array([s["T"] for s in slices])
    ws = [svi_w(k, *s["params"]) for s in slices]
    if T <= Ts[0]:
        return ws[0] * T / Ts[0]
    if T >= Ts[-1]:
        return ws[-1] * T / Ts[-1]
    i = int(np.searchsorted(Ts, T)) - 1
    a = (T - Ts[i]) / (Ts[i + 1] - Ts[i])
    return (1 - a) * ws[i] + a * ws[i + 1]


def svi_iv_grid(slices, moneyness, days, S0, r, q, extrapolate=False):
    """K/S × 일수 격자의 SVI 내재변동성. extrapolate=False면 관측 범위 밖은 비운다."""
    Z = np.full((len(days), len(moneyness)), np.nan)
    kmin = min(s["k_min"] for s in slices)
    kmax = max(s["k_max"] for s in slices)
    for i, dd in enumerate(days):
        T = dd / 365.0
        k = np.log(np.asarray(moneyness)) - (r - q) * T
        w = svi_total_variance(slices, k, T)
        iv = np.sqrt(np.maximum(w, 0) / T)
        if not extrapolate:
            iv = np.where((k >= kmin - 0.02) & (k <= kmax + 0.02), iv, np.nan)
        Z[i] = iv
    return Z


# ---------------------------------------------------------------
# 4. 헤스톤: 벡터화 가격과 전체 곡면 보정
# ---------------------------------------------------------------
_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)


def _quad_nodes(U, panels):
    """[0, U] 를 panels 개 구간으로 나눈 가우스–르장드르 마디와 가중치."""
    edges = np.linspace(0.0, U, panels + 1)
    u = ((edges[1:] - edges[:-1])[:, None] * (_GL_X[None, :] + 1) / 2 + edges[:-1][:, None]).ravel()
    w = ((edges[1:] - edges[:-1])[:, None] / 2 * _GL_W[None, :]).ravel()
    return u, w


def _cutoff(S, T, r, q, v0, kappa, theta, xi, rho, tol=1e-10):
    """특성함수 크기가 tol 아래로 떨어지는 적분 상한 U (헤스톤은 꼬리가 지수적으로만 줄어 넉넉히 잡는다)."""
    U = 25.0
    while U < 20000:
        if abs(heston_cf(np.array([U]), S, T, r, q, v0, kappa, theta, xi, rho)[0]) / U < tol:
            return U
        U *= 1.6
    return U


def heston_prices(S, Ks, T, r, q, v0, kappa, theta, xi, rho, options):
    """한 만기의 여러 행사가 헤스톤 가격을 한 번에 (특성함수는 만기당 한 번 계산)."""
    Ks = np.asarray(Ks, float)
    xi = max(xi, 1e-4)
    U = _cutoff(S, T, r, q, v0, kappa, theta, xi, rho)
    u, w = _quad_nodes(U, int(min(max(math.ceil(U / 20.0), 8), 120)))
    F = S * math.exp((r - q) * T)
    cf2 = heston_cf(u, S, T, r, q, v0, kappa, theta, xi, rho)
    cf1 = heston_cf(u - 1j, S, T, r, q, v0, kappa, theta, xi, rho) / F
    E = np.exp(-1j * np.outer(np.log(Ks), u))                       # (nK, nu)
    P1 = 0.5 + (E * (cf1 / (1j * u))[None, :]).real @ w / math.pi
    P2 = 0.5 + (E * (cf2 / (1j * u))[None, :]).real @ w / math.pi
    call = S * math.exp(-q * T) * P1 - Ks * math.exp(-r * T) * P2
    put = call - S * math.exp(-q * T) + Ks * math.exp(-r * T)
    opts = np.asarray(options)
    return np.where(opts == "call", call, put)


HESTON_NAMES = ("v0", "kappa", "theta", "xi", "rho")
HESTON_BOUNDS = ((1e-4, 4.0), (0.05, 15.0), (1e-4, 4.0), (0.01, 5.0), (-0.999, 0.999))


def calibrate_heston_surface(df, x0=None, holdout=True, max_nfev=300):
    """모든 만기의 외가격 호가에 헤스톤 5개 파라미터를 맞춘다.

    잔차 = (헤스톤 가격 − 유럽형 환산 중간호가) / 베가 ≈ IV 차이, 호가 폭이 좁은 계약에 더 큰 무게.
    holdout=True면 만기마다 행사가 순서로 셋 중 하나를 빼고 맞춘 뒤 그 계약으로 채점한 결과도 낸다.
    반환: {"params", "rmse_fit", "rmse_holdout", "by_expiry", "feller", "n"}
    """
    df = df.reset_index(drop=True)
    groups = [(e, g.sort_values("K")) for e, g in df.groupby("만기", sort=False)]
    hold = np.zeros(len(df), bool)
    for _, g in groups:
        idx = g.index.to_numpy()
        hold[idx[np.arange(len(idx)) % 3 == 1]] = True
    vega = np.maximum(df["vega"].to_numpy(), 1e-6 * df["S0"].to_numpy())
    wt = 1.0 / np.sqrt(np.maximum(df["iv_half_spread"].to_numpy(), 0.002) / 0.01)

    def model_prices(p, mask):
        out = np.full(len(df), np.nan)
        for _, g in groups:
            idx = g.index.to_numpy()
            idx = idx[mask[idx]]
            if len(idx) == 0:
                continue
            r0 = df.loc[idx[0]]
            out[idx] = heston_prices(r0["S0"], df.loc[idx, "K"], r0["T"], r0["r"], r0["q"], *p,
                                     df.loc[idx, "권리"].to_numpy())
        return out

    def fit(mask, n_starts=4):
        y = df["eu_mid"].to_numpy()

        def resid(p):
            m = model_prices(p, mask)
            return ((m - y) / vega * wt)[mask]

        lo = [b[0] for b in HESTON_BOUNDS]
        hi = [b[1] for b in HESTON_BOUNDS]
        atm_short = float(np.sqrt(df.loc[df["T"] == df["T"].min(), "w"].median() / df["T"].min()))
        atm_long = float(np.sqrt(df.loc[df["T"] == df["T"].max(), "w"].median() / df["T"].max()))
        starts = [[atm_short**2, 2.0, atm_long**2, 1.0, -0.6], [atm_short**2, 5.0, atm_long**2, 2.0, -0.4],
                  [atm_short**2, 1.0, atm_long**2, 0.5, -0.8]]
        if x0:
            starts.insert(0, [x0[n] for n in HESTON_NAMES])
        best = None
        for z0 in starts[:n_starts]:
            z0 = np.clip(z0, lo, hi)
            try:
                res = least_squares(resid, z0, bounds=(lo, hi), x_scale="jac", max_nfev=max_nfev)
            except Exception:  # noqa: BLE001
                continue
            if np.isfinite(res.cost) and (best is None or res.cost < best.cost):
                best = res
        if best is None:
            raise ValueError("헤스톤 전체 곡면 보정이 수렴하지 않았습니다.")
        return best.x

    def iv_errors(p, mask):
        m = model_prices(p, np.ones(len(df), bool))
        ivm = iv_vec(m, df["S0"], df["K"], df["T"], df["r"], df["q"], df["권리"].to_numpy())
        return ivm, (ivm - df["iv"].to_numpy())

    result = {}
    p = fit(np.ones(len(df), bool))
    if holdout and (~hold).sum() >= 8 and hold.sum() >= 3:
        # 홀드아웃: 평가 계약을 빼고 다시 맞춘다. 출발점이 같은 결과에 쏠리지 않도록 여러 출발점을 그대로 쓴다.
        p_tr = fit(~hold, n_starts=2)
        _, err_tr = iv_errors(p_tr, None)
        result["rmse_holdout"] = float(np.sqrt(np.nanmean(err_tr[hold] ** 2)))
        result["rmse_train_part"] = float(np.sqrt(np.nanmean(err_tr[~hold] ** 2)))
        result["in_band_holdout"] = float(np.mean(
            (np.abs(err_tr[hold]) <= df["iv_half_spread"].to_numpy()[hold])))
    ivm, err = iv_errors(p, None)
    params = dict(zip(HESTON_NAMES, (float(x) for x in p)))
    df_out = df.assign(heston_iv=ivm, heston_err=err)
    by = []
    for e, g in df_out.groupby("만기", sort=False):
        by.append({"만기": e, "남은 일수": float(g["days"].iloc[0]), "계약 수": len(g),
                   "헤스톤 IV RMSE (%p)": float(np.sqrt(np.nanmean(g["heston_err"] ** 2)) * 100),
                   "호가 폭 안 (%)": float(np.mean(np.abs(g["heston_err"]) <= g["iv_half_spread"]) * 100)})
    result.update({"params": params, "rmse_fit": float(np.sqrt(np.nanmean(err**2))), "by_expiry": by,
                   "feller": (2 * params["kappa"] * params["theta"], params["xi"] ** 2), "n": len(df),
                   "table": df_out})
    return result


def heston_iv_grid(params, moneyness, days, S0, r, q):
    Z = np.full((len(days), len(moneyness)), np.nan)
    m = np.asarray(moneyness)
    for i, dd in enumerate(days):
        T = dd / 365.0
        K = S0 * m
        opts = np.where(K < S0, "put", "call")
        pr = heston_prices(S0, K, T, r, q, *[params[n] for n in HESTON_NAMES], opts)
        Z[i] = iv_vec(pr, S0, K, T, r, q, opts)
    return Z


# ---------------------------------------------------------------
# 5. 한 번에: 정밀 보정 파이프라인
# ---------------------------------------------------------------
def calibrate_surface(items, american=True, x0=None, progress=None, steps=200):
    """호가 → 미국형 보정 IV → 무차익 검사 → SVI → 헤스톤 전체 보정. 결과 dict."""
    df = prepare_quotes(items, american=american, steps=steps,
                        progress=(lambda f: progress(0.6 * f, "미국형 보정 IV 계산")) if progress else None)
    if df.empty or df["만기"].nunique() < 1:
        raise ValueError("계산할 수 있는 양방향 호가가 없습니다.")
    df = arbitrage_flags(df)
    if progress:
        progress(0.65, "SVI 맞춤")
    clean = df[df["검사"] == "통과"]
    slices = fit_svi_surface(clean if len(clean) >= 10 else df)
    if progress:
        progress(0.75, "헤스톤 전체 곡면 보정")
    heston = calibrate_heston_surface(clean if len(clean) >= 10 else df, x0=x0)
    if progress:
        progress(1.0, "완료")
    return {"quotes": df, "svi": slices, "heston": heston, "american": american}
