"""
딥 헤징 (Buehler et al., 2019, "Deep hedging")
=============================================
옵션 하나를 판 사람이 만기까지 매일 주식 보유량을 정해 위험을 줄이는 문제를,
작은 신경망이 직접 배우게 한다.

- 시장: 헤스톤(변동성도 움직임) 또는 블랙-숄즈(GBM) 경로
- 거래: 하루 한 번 재조정, 거래할 때마다 거래대금의 c 비율만큼 수수료
- 목표: 헤지 후 손실 L의 CVaR_α(최악 (1-α) 평균)를 최소화
- 신경망 입력: 남은 기간 비율, 표준화한 로그 머니니스, 현재 변동성, 직전 보유량
  (직전 보유량을 넣어야 "조금 움직였을 땐 거래하지 않는" 규칙을 배울 수 있다)
- 외부 딥러닝 라이브러리 없이 numpy로 순전파·역전파(시간 역전파)·Adam을 직접 구현한다.

금액은 모두 0시점으로 할인한 값이다. 배당은 현금으로 받고 차입·예치는 금리 r로 한다고 보면,
보유량 δ(주)로 얻는 할인 손익은 δ·e^{-qt}·(X_{k+1}-X_k), X_t = S_t·e^{-(r-q)t} 이다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from models import _crr_params, binomial_price, bs_delta, bs_price, heston_price, implied_vol


# ---------------------------------------------------------------
# 1. 주가 경로
# ---------------------------------------------------------------
def simulate_market(S0, T, r, q, n_steps, n_paths, model="heston", sigma=0.2, hp=None,
                    seed=0, substeps=4):
    """헤지 시점(n_steps+1개)의 주가와 순간 변동성 경로.

    헤스톤은 하루를 substeps개로 쪼개 오일러(완전 절단)로 생성하고 헤지 시점 값만 남긴다.
    대조변수(Z, -Z 쌍)를 써서 경로 수가 짝수가 되게 한다.
    """
    rng = np.random.default_rng(seed)
    half = (n_paths + 1) // 2
    n = 2 * half
    dt = T / n_steps
    t = np.linspace(0.0, T, n_steps + 1)
    S = np.empty((n, n_steps + 1))
    vol = np.empty((n, n_steps + 1))
    S[:, 0] = S0
    if model == "binomial":
        # CRR 나무: 재조정 한 번에 한 단계, 위험중립 확률 p로 오르거나 내림
        _, u, d, p, _ = _crr_params(T, r, sigma, q, n_steps)
        vol[:] = sigma
        up = rng.random((n, n_steps)) < p
        S[:, 1:] = S0 * np.cumprod(np.where(up, u, d), axis=1)
        return t, S, vol
    if model == "gbm":
        vol[:] = sigma
        for k in range(n_steps):
            z = rng.standard_normal(half)
            z = np.concatenate([z, -z])
            S[:, k + 1] = S[:, k] * np.exp((r - q - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * z)
        return t, S, vol
    hp = hp or {}
    v0, kappa = hp.get("v0", sigma**2), hp.get("kappa", 2.0)
    theta, xi, rho = hp.get("theta", sigma**2), hp.get("xi", 0.5), hp.get("rho", -0.7)
    h = dt / substeps
    lnS = np.full(n, math.log(S0))
    v = np.full(n, v0)
    vol[:, 0] = math.sqrt(v0)
    for k in range(n_steps):
        for _ in range(substeps):
            z1 = rng.standard_normal(half)
            z2 = rng.standard_normal(half)
            z1 = np.concatenate([z1, -z1])
            z2 = np.concatenate([z2, -z2])
            w2 = rho * z1 + math.sqrt(1 - rho**2) * z2
            vp = np.maximum(v, 0.0)
            lnS += (r - q - 0.5 * vp) * h + np.sqrt(vp * h) * z1
            v = v + kappa * (theta - vp) * h + xi * np.sqrt(vp * h) * w2
        S[:, k + 1] = np.exp(lnS)
        vol[:, k + 1] = np.sqrt(np.maximum(v, 0.0))
    return t, S, vol


# ---------------------------------------------------------------
# 2. 손익 계산 (어떤 헤지 비율이든 공통)
# ---------------------------------------------------------------
def hedge_pnl(delta, t, S, K, T, r, q, cost, option="call"):
    """옵션 매도 + 헤지의 할인 손익 Z (프리미엄 제외) 와 구성 요소.

    delta: (경로, n_steps) 각 헤지 시점의 보유 주식 수. 마지막 시점(만기)에는 거래하지 않는다.
    Z = 매매 손익 − 수수료 − 할인한 옵션 지급액.  손실 L = −Z.
    """
    X = S * np.exp(-(r - q) * t)
    gains = np.sum(delta * np.exp(-q * t[:-1]) * np.diff(X, axis=1), axis=1)
    prev = np.concatenate([np.zeros((delta.shape[0], 1)), delta[:, :-1]], axis=1)
    trade = np.abs(delta - prev)
    costs = cost * np.sum(trade * S[:, :-1] * np.exp(-r * t[:-1]), axis=1)
    ST = S[:, -1]
    pay = np.maximum(ST - K, 0.0) if option == "call" else np.maximum(K - ST, 0.0)
    pay = math.exp(-r * T) * pay
    return {"Z": gains - costs - pay, "gains": gains, "costs": costs, "payoff": pay,
            "turnover": trade.sum(axis=1)}


def cvar(loss, alpha):
    """CVaR_α: 손실 상위 (1-α) 꼬리의 평균 (α=0이면 평균)."""
    loss = np.asarray(loss)
    if alpha <= 0:
        return float(loss.mean())
    var = np.quantile(loss, alpha)
    tail = loss[loss >= var]
    return float(tail.mean())


def binomial_delta_path(t, S, K, T, r, q, sigma, option="call"):
    """이항 나무의 복제 델타 e^{-qΔt}(V_u − V_d)/(S_u − S_d). 이 나무에서는 수수료가 없으면 위험이 정확히 0이 된다."""
    n_steps = S.shape[1] - 1
    _, u, d, p, disc = _crr_params(T, r, sigma, q, n_steps)
    S0 = S[0, 0]
    values = [None] * (n_steps + 1)                    # values[k][j], j = 상승 횟수
    j = np.arange(n_steps + 1)
    ST = S0 * u**j * d ** (n_steps - j)
    values[n_steps] = np.maximum(ST - K, 0.0) if option == "call" else np.maximum(K - ST, 0.0)
    for k in range(n_steps - 1, -1, -1):
        values[k] = disc * (p * values[k + 1][1:] + (1 - p) * values[k + 1][:-1])
    delta = np.empty((S.shape[0], n_steps))
    for k in range(n_steps):
        ups = np.rint((np.log(S[:, k] / S0) / math.log(u) + k) / 2).astype(int)
        ups = np.clip(ups, 0, k)
        vu, vd = values[k + 1][ups + 1], values[k + 1][ups]
        su, sd = S[:, k] * u, S[:, k] * d
        delta[:, k] = math.exp(-q * T / n_steps) * (vu - vd) / (su - sd)
    return delta


def bs_delta_path(t, S, K, T, r, q, sigma, option="call"):
    """매 시점 블랙-숄즈 델타(주 수, 옵션 매도의 헤지이므로 같은 부호로 보유)."""
    tau = np.maximum(T - t[:-1], 1e-12)
    return bs_delta(S[:, :-1], K, tau[None, :], r, sigma, q, option)


# ---------------------------------------------------------------
# 3. 신경망 (순전파 / 시간 역전파)
# ---------------------------------------------------------------
def init_params(n_in=4, hidden=(24, 24), seed=0, dtype=np.float64):
    rng = np.random.default_rng(seed)
    sizes = (n_in, *hidden, 1)
    params = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        params.append((rng.standard_normal((a, b)) * math.sqrt(1.0 / a)).astype(dtype))
        params.append(np.zeros(b, dtype=dtype))
    return params


def _features(k, t, S, vol, K, T, sig_ref, d_prev, sign):
    tau = (T - t[k]) / T
    m = np.log(S[:, k] / K) / (sig_ref * math.sqrt(T))
    v = vol[:, k] / sig_ref - 1.0
    return np.column_stack([np.full(S.shape[0], tau), m, v, sign * d_prev])


def forward(params, t, S, vol, K, T, sig_ref, option="call", keep=False):
    """모든 헤지 시점의 보유량 δ (경로, n_steps). keep=True면 역전파용 중간값도 돌려준다."""
    sign = 1.0 if option == "call" else -1.0
    n, n_steps = S.shape[0], S.shape[1] - 1
    nl = len(params) // 2
    delta = np.empty((n, n_steps))
    d_prev = np.zeros(n)
    cache = []
    for k in range(n_steps):
        x = _features(k, t, S, vol, K, T, sig_ref, d_prev, sign).astype(params[0].dtype, copy=False)
        acts = [x]
        h = x
        for li in range(nl):
            W, b = params[2 * li], params[2 * li + 1]
            z = h @ W + b
            h = np.tanh(z) if li < nl - 1 else z
            acts.append(h)
        s = 1.0 / (1.0 + np.exp(-h[:, 0]))
        d = sign * s
        delta[:, k] = d
        if keep:
            cache.append((acts, s))
        d_prev = d
    return (delta, cache) if keep else delta


def backward(params, cache, g_delta, option="call"):
    """dLoss/dδ (경로, n_steps)를 받아 파라미터 기울기를 계산 (시간 역전파).

    δ_k는 다음 시점 입력(직전 보유량)으로 다시 들어가므로, 뒤 시점에서 오는 기울기를 더해 준다.
    """
    sign = 1.0 if option == "call" else -1.0
    nl = len(params) // 2
    grads = [np.zeros_like(p) for p in params]
    n_steps = g_delta.shape[1]
    carry = np.zeros(g_delta.shape[0])          # 다음 시점 입력에서 돌아오는 dLoss/dδ_k
    for k in range(n_steps - 1, -1, -1):
        acts, s = cache[k]
        gd = g_delta[:, k] + carry
        gh = (gd * sign * s * (1 - s))[:, None].astype(params[0].dtype, copy=False)   # 출력층(선형) 기울기
        for li in range(nl - 1, -1, -1):
            W = params[2 * li]
            h_in = acts[li]
            grads[2 * li] += h_in.T @ gh
            grads[2 * li + 1] += gh.sum(axis=0)
            gh = gh @ W.T
            if li > 0:
                gh = gh * (1 - acts[li] ** 2)      # tanh 미분
        carry = gh[:, 3].astype(np.float64) * sign      # 입력의 4번째(직전 보유량) 기울기
    return grads


def loss_and_grad_delta(delta, t, S, K, T, r, q, cost, alpha, option="call"):
    """CVaR_α(L) 와 dCVaR/dδ. 배치의 VaR를 기준점으로 쓰는 Rockafellar–Uryasev 형태."""
    res = hedge_pnl(delta, t, S, K, T, r, q, cost, option)
    L = -res["Z"]
    n = L.size
    if alpha > 0:
        w = np.quantile(L, alpha)
        tail = (L > w).astype(float)
        loss = w + np.sum(np.maximum(L - w, 0.0)) / ((1 - alpha) * n)
        dL = tail / ((1 - alpha) * n)
    else:
        loss = L.mean()
        dL = np.full(n, 1.0 / n)
    # L = −gains + costs + pay
    X = S * np.exp(-(r - q) * t)
    dgain = np.exp(-q * t[:-1]) * np.diff(X, axis=1)            # ∂gains/∂δ_k
    Sd = S[:, :-1] * np.exp(-r * t[:-1])
    prev = np.concatenate([np.zeros((delta.shape[0], 1)), delta[:, :-1]], axis=1)
    sgn = np.sign(delta - prev)
    nxt = np.concatenate([sgn[:, 1:] * Sd[:, 1:], np.zeros((delta.shape[0], 1))], axis=1)
    dcost = cost * (sgn * Sd - nxt)                              # ∂costs/∂δ_k
    g = dL[:, None] * (-dgain + dcost)
    return float(loss), g


@dataclass
class DeepHedgeResult:
    params: list
    history: list = field(default_factory=list)
    sig_ref: float = 0.2


def train(t, S, vol, K, T, r, q, cost, alpha=0.95, option="call", sig_ref=0.2,
          hidden=(24, 24), iters=300, batch=8192, lr=5e-3, seed=0, progress=None):
    """Adam으로 CVaR를 최소화. progress(i, iters, loss)를 주면 진행 상황을 알린다."""
    rng = np.random.default_rng(seed + 1000)
    params = init_params(4, hidden, seed, dtype=np.float32)   # 학습은 float32로 (속도 약 2배)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    b1, b2, eps = 0.9, 0.999, 1e-8
    n = S.shape[0]
    hist = []
    for it in range(1, iters + 1):
        idx = rng.choice(n, size=min(batch, n), replace=False)
        Sb, vb = S[idx], vol[idx]
        delta, cache = forward(params, t, Sb, vb, K, T, sig_ref, option, keep=True)
        loss, gd = loss_and_grad_delta(delta, t, Sb, K, T, r, q, cost, alpha, option)
        grads = backward(params, cache, gd, option)
        step = lr * (0.1 ** (it / iters))       # 학습률을 끝으로 갈수록 줄임
        for j, gj in enumerate(grads):
            m[j] = b1 * m[j] + (1 - b1) * gj
            v[j] = b2 * v[j] + (1 - b2) * gj**2
            mh = m[j] / (1 - b1**it)
            vh = v[j] / (1 - b2**it)
            params[j] -= step * mh / (np.sqrt(vh) + eps)
        hist.append(loss)
        if progress is not None and (it % 10 == 0 or it == iters):
            progress(it, iters, loss)
    return DeepHedgeResult(params=params, history=hist, sig_ref=sig_ref)


# ---------------------------------------------------------------
# 4. 실험 한 번: 학습 경로로 배우고, 새 경로로 평가
# ---------------------------------------------------------------
def reference_vol(S0, K, T, r, q, model, sigma, hp, option="call", n_steps=30):
    """블랙-숄즈 델타에 쓸 변동성과 받을 프리미엄(그 시장의 모형 가격).

    헤스톤 시장이면 헤스톤 가격의 내재변동성, 이항 시장이면 같은 단계 수의 이항 가격."""
    if model == "binomial":
        return sigma, binomial_price(S0, K, T, r, sigma, q, option, steps=n_steps)
    if model == "gbm":
        return sigma, bs_price(S0, K, T, r, sigma, q, option)
    price = heston_price(S0, K, T, r, q=q, option=option, **hp)
    iv = implied_vol(price, S0, K, T, r, q, option)
    if iv is None or not np.isfinite(iv):
        iv = math.sqrt(hp["v0"])
    return float(iv), float(price)


def run_experiment(S0, K, T, r, q, *, option="call", model="heston", sigma=0.2, hp=None,
                   cost=0.002, alpha=0.95, n_steps=30, n_train=20_000, n_test=20_000,
                   iters=300, batch=8192, hidden=(24, 24), seed=2026, progress=None,
                   params=None, history=None, eval_model=None, eval_sigma=None, eval_hp=None,
                   eval_paths=None):
    """학습 시장(model)에서 배우고 평가 시장(eval_model, 기본은 같은 시장)의 새 경로로 평가한다.

    params를 주면 학습을 건너뛰고 그 가중치로 평가만 한다(미리 학습한 예시).
    교차 평가에서는 판매자가 학습 시장이 맞다고 믿는다고 본다. 즉 프리미엄과 블랙-숄즈 델타의 변동성은
    학습 시장 기준이고, 실제 주가만 평가 시장에서 나온다.
    """
    hp = hp or {}
    eval_model = eval_model or model
    eval_sigma = sigma if eval_sigma is None else eval_sigma
    eval_hp = hp if eval_hp is None else eval_hp
    sig_ref, premium = reference_vol(S0, K, T, r, q, model, sigma, hp, option, n_steps)
    if params is None:
        t, Str, vtr = simulate_market(S0, T, r, q, n_steps, n_train, model, sigma, hp, seed)
        model_res = train(t, Str, vtr, K, T, r, q, cost, alpha, option, sig_ref, hidden, iters,
                          batch=batch, seed=seed, progress=progress)
    else:
        model_res = DeepHedgeResult(params=list(params), history=list(history or []), sig_ref=sig_ref)
    block = 1
    if eval_paths is not None:          # 실제 주가 구간 (real_windows 결과)
        t, Ste, vte = eval_paths["t"], eval_paths["S"], eval_paths["vol"]
        eval_model, block = "real", max(1, int(eval_paths.get("block", 1)))
    else:
        t, Ste, vte = simulate_market(S0, T, r, q, n_steps, n_test, eval_model, eval_sigma, eval_hp, seed + 1)
    d_dh = forward(model_res.params, t, Ste, vte, K, T, sig_ref, option)
    d_bs = bs_delta_path(t, Ste, K, T, r, q, sig_ref, option)
    d_none = np.zeros_like(d_bs)
    methods = [("헤지 안 함", d_none), ("블랙-숄즈 델타", d_bs), ("딥 헤징", d_dh)]
    d_bin = None
    if eval_model == "binomial":
        d_bin = binomial_delta_path(t, Ste, K, T, r, q, eval_sigma, option)
        methods.insert(2, ("이항 복제 델타", d_bin))
    rows = {}
    pnl = {}
    for name, d in methods:
        res = hedge_pnl(d, t, Ste, K, T, r, q, cost, option)
        L = -res["Z"]
        p = premium + res["Z"]
        pnl[name] = p
        rows[name] = {
            "평균 손익": float(p.mean()),
            "손익 표준편차": float(p.std()),
            "최악 5% 평균 손익": -cvar(-p, 0.95),
            "평균 수수료": float(res["costs"].mean()),
            "평균 거래량(주)": float(res["turnover"].mean()),
            "필요 프리미엄": cvar(L, alpha),
        }
    gap, gap_se = cvar_gap(pnl["딥 헤징"], pnl["블랙-숄즈 델타"], seed=seed, block=block)
    return {"eval_info": ({k: v for k, v in eval_paths.items() if k not in ("t", "S", "vol")} if eval_paths else None),"gap": gap, "gap_se": gap_se, "t": t, "S": Ste, "vol": vte, "delta_dh": d_dh, "delta_bs": d_bs,
            "delta_bin": d_bin, "pnl": pnl,
            "table": rows, "premium": premium, "sig_ref": sig_ref, "history": model_res.history,
            "params": model_res.params, "settings": dict(S0=S0, K=K, T=T, r=r, q=q, option=option,
            model=model, cost=cost, alpha=alpha, n_steps=n_steps, n_train=n_train, n_test=n_test,
            iters=iters, batch=batch, seed=seed, eval_model=eval_model, eval_sigma=eval_sigma,
            eval_hp=dict(eval_hp), sigma=sigma, hp=dict(hp))}


def cvar_gap(p_a, p_b, level=0.95, n_boot=300, seed=0, block=1):
    """최악 5% 평균 손익의 차이(a − b)와 짝지은 부트스트랩 표준오차.

    block>1이면 이웃한 표본이 겹치는 실제 주가 구간용으로, 연속한 block개씩 묶어 뽑는다(이동 블록 부트스트랩).
    """
    gap = -cvar(-p_a, level) + cvar(-p_b, level)
    rng = np.random.default_rng(seed + 7)
    n = p_a.size
    block = int(min(max(block, 1), max(n // 2, 1)))
    boots = np.empty(n_boot)
    for i in range(n_boot):
        if block > 1:
            starts = rng.integers(0, n - block + 1, int(np.ceil(n / block)))
            idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        else:
            idx = rng.integers(0, n, n)
        boots[i] = -cvar(-p_a[idx], level) + cvar(-p_b[idx], level)
    return float(gap), float(boots.std())


def small_trade_share(delta, tol=0.01):
    """첫 매수를 뺀 재조정 중 보유량 변화가 tol주 미만인 비율."""
    d = np.abs(np.diff(delta, axis=1))
    return float((d < tol).mean()) if d.size else 0.0


def interpret(res):
    """결과표를 규칙 기반 문장으로 바꾼다 (API 키 불필요)."""
    tb = res["table"]
    bs, dh, nh = tb["블랙-숄즈 델타"], tb["딥 헤징"], tb["헤지 안 함"]
    s = res["settings"]
    out = []
    out.append(f"옵션을 팔고 헤지하지 않으면 최악 5% 평균 손익이 {nh['최악 5% 평균 손익']:.2f}이고, "
               f"블랙-숄즈 델타로 {res['delta_bs'].shape[1]}번 재조정하며 헤지하면 {bs['최악 5% 평균 손익']:.2f}, "
               f"딥 헤징은 {dh['최악 5% 평균 손익']:.2f}입니다.")
    gap, se = res["gap"], res["gap_se"]
    if abs(gap) <= 2 * se:
        out.append(f"두 방법의 꼬리 손실 차이({gap:+.2f})는 평가 경로를 다시 뽑을 때 생기는 오차(±{2 * se:.2f}) 안에 있어, "
                   "이 설정에서는 우열을 가릴 수 없습니다.")
    elif gap > 0:
        out.append(f"학습에 쓰지 않은 경로에서 딥 헤징이 꼬리 손실을 {gap:.2f}만큼 줄였고, "
                   f"이는 표본 오차(±{2 * se:.2f})보다 큽니다.")
    else:
        out.append(f"이번 설정에서는 딥 헤징의 꼬리 손실이 {-gap:.2f}만큼 더 크고 표본 오차(±{2 * se:.2f})보다 큽니다. "
                   "학습이 덜 되었을 수 있으니 학습 반복이나 경로 수를 늘려 보세요.")
    if s["cost"] > 0:
        ratio = dh["평균 거래량(주)"] / max(bs["평균 거래량(주)"], 1e-12)
        out.append(f"수수료가 {s['cost'] * 100:.2f}%일 때 딥 헤징의 거래량은 블랙-숄즈 델타의 {ratio * 100:.0f}%이고, "
                   f"평균 수수료는 {bs['평균 수수료']:.3f} → {dh['평균 수수료']:.3f}입니다.")
        f_bs, f_dh = small_trade_share(res["delta_bs"]), small_trade_share(res["delta_dh"])
        if f_dh > f_bs + 0.05:
            out.append(f"보유량을 0.01주 미만만 바꾼 날의 비율이 블랙-숄즈 델타 {f_bs * 100:.0f}%, 딥 헤징 {f_dh * 100:.0f}%로, "
                       "딥 헤징은 주가가 조금 움직인 날에는 거래를 미루는 규칙을 배웠습니다.")
    elif s["model"] == s.get("eval_model", s["model"]) and s["model"] != "binomial":
        mad = float(np.abs(res["delta_dh"] - res["delta_bs"]).mean())
        if s["model"] == "gbm":
            out.append(f"블랙-숄즈 시장에 수수료가 없으면 이론상 블랙-숄즈 델타에 가까운 규칙이 좋아야 합니다. "
                       f"학습한 보유량과 델타의 평균 차이는 {mad:.3f}주로, "
                       + ("신경망이 이론의 답에 가깝게 학습했습니다." if mad < 0.05 else
                          "아직 차이가 커서 학습 반복을 늘려 볼 필요가 있습니다."))
        else:
            out.append(f"학습한 보유량과 블랙-숄즈 델타의 평균 차이는 {mad:.3f}주입니다. 수수료가 없어도 차이가 나는 것은 "
                       "변동성이 움직이는 시장에서는 델타가 최선의 헤지가 아니기 때문입니다.")
    if "이항 복제 델타" in tb:
        rb = tb["이항 복제 델타"]
        txt = (f"이항 시장에서 매 단계 이항 복제 델타로 헤지하면 최악 5% 평균 손익은 {abs(rb['최악 5% 평균 손익']):.2f}"
               + "입니다" + (". 위험이 정확히 0이 되는 정답입니다. " if s["cost"] == 0 else ". "))
        if s["cost"] == 0:
            mad = float(np.abs(res["delta_dh"] - res["delta_bin"]).mean())
            txt += (f"딥 헤징은 {dh['최악 5% 평균 손익']:.2f}로 헤지 안 함({nh['최악 5% 평균 손익']:.2f})의 위험을 대부분 없앴지만 "
                    f"0까지는 못 갔습니다. 보유량은 정답과 평균 {mad:.3f}주 차이로, 이 작은 차이가 남은 손실의 원인입니다. "
                    "정답이 있는 시장에서 신경망의 근사 오차를 직접 잴 수 있는 검증입니다.")
        out.append(txt)
    em = s.get("eval_model", s["model"])
    same = em == s["model"] and (em != "heston" or s.get("eval_hp", s.get("hp")) == s.get("hp")) and \
        (em == "heston" or abs(s.get("eval_sigma", 0) - s.get("sigma", 0)) < 1e-12)
    names = {"gbm": "블랙-숄즈", "heston": "헤스톤", "binomial": "이항", "real": "실제 주가"}
    if not same:
        out.append(f"교차 평가입니다: {names[s['model']]} 시장에서 학습하고 {names[em]} 시장"
                   + (" (다른 파라미터)" if em == s["model"] else "") + "의 경로로 평가했습니다. "
                   "프리미엄과 블랙-숄즈 델타의 변동성은 학습 시장 기준이므로, 판매자가 틀린 모형을 믿은 상황입니다. "
                   + ("이 상황에서도 딥 헤징이 블랙-숄즈 델타보다 꼬리 손실이 작습니다." if gap > 2 * se else
                      "이 상황에서는 딥 헤징의 장점이 사라졌습니다. 학습한 시장과 실제 시장이 다르면 학습한 규칙도 맞지 않을 수 있습니다."
                      if gap < -2 * se else "이 상황에서는 두 방법의 차이가 표본 오차 안에 있습니다."))
    info = res.get("eval_info")
    if em == "real" and info:
        out.append(f"실제 주가 구간은 {info['start']}~{info['end']}의 {info['days']}거래일짜리 {info['n_windows']}개이지만, "
                   f"서로 많이 겹쳐 독립인 구간은 약 {info['n_independent']}개뿐입니다. 그래서 표본 오차(±)를 겹침을 고려해 "
                   "넓게 잡았고, 그 기간의 주가 흐름(상승·하락 추세)에 결과가 크게 좌우됩니다. "
                   f"이 기간의 실현 변동성은 {info['realized_vol'] * 100:.1f}%로, 학습 때 가정한 "
                   f"{res['sig_ref'] * 100:.1f}%와 {'비슷합니다' if abs(info['realized_vol'] - res['sig_ref']) < 0.08 else '차이가 큽니다'}.")
    if em == "heston":
        out.append("헤스톤 시장은 변동성이 움직여 주식만으로는 위험을 완전히 없앨 수 없으므로, "
                   "수수료가 없어도 손익이 0 주변에 퍼집니다.")
    out.append(f"최악 {(1 - s['alpha']) * 100:.0f}% 평균 손실을 0으로 만들려면 프리미엄을 "
               f"블랙-숄즈 델타 기준 {bs['필요 프리미엄']:.2f}, 딥 헤징 기준 {dh['필요 프리미엄']:.2f} 받아야 합니다 "
               f"(모형 가격 {res['premium']:.2f}).")
    return out


# ---------------------------------------------------------------
# 5. 미리 학습한 예시 (pretrained/ 폴더)
# ---------------------------------------------------------------
PRETRAINED_DIR = __import__("pathlib").Path(__file__).with_name("pretrained")


def load_pretrained(directory=None):
    """미리 학습한 가중치와 설정. 파일이 없으면 None."""
    import json
    d = __import__("pathlib").Path(directory) if directory else PRETRAINED_DIR
    npz, js = d / "deep_hedge_pretrained.npz", d / "deep_hedge_pretrained.json"
    if not (npz.exists() and js.exists()):
        return None
    meta = json.loads(js.read_text(encoding="utf-8"))
    arr = np.load(npz)
    for c in meta["cases"]:
        c["params"] = [arr[f"{c['name']}__p{i}"] for i in range(c["n_params"])]
        c["history"] = arr[f"{c['name']}__history"].astype(float).tolist()
    return meta


def run_pretrained(meta, case, eval_model=None, eval_sigma=None, eval_hp=None, eval_paths=None):
    """미리 학습한 가중치로 평가 경로(시드+1)에서 다시 평가한다. eval_*를 주면 교차 평가."""
    cm = dict(meta["common"])
    return run_experiment(meta["S0"], meta["K"], meta["T"], meta["r"], meta["q"], model=case["model"],
                          sigma=case.get("sigma", math.sqrt(meta["hp"]["v0"])), hp=meta["hp"], cost=case["cost"],
                          eval_model=eval_model, eval_sigma=eval_sigma, eval_hp=eval_hp, eval_paths=eval_paths,
                          option=cm["option"], n_steps=cm["n_steps"], n_train=cm["n_train"], n_test=cm["n_test"],
                          iters=cm["iters"], batch=cm["batch"], seed=cm["seed"],
                          params=case["params"], history=case["history"])


# ---------------------------------------------------------------
# 6. 실제 주가 구간으로 평가
# ---------------------------------------------------------------
def real_windows(close, T, n_steps, S0, vol_window=20, step=1):
    """일별 종가에서 만기 길이(거래일 round(T·252))의 구간을 하루씩 밀어 가며 잘라 낸다.

    각 구간은 시작가를 S0로 맞춰(비율 유지) 학습 때와 같은 머니니스가 되게 하고,
    재조정 시점은 구간 안에서 n_steps번 고르게 둔다. 신경망의 변동성 입력은 직전 vol_window일의 실현 변동성(연율)이다.
    이웃 구간은 대부분 겹치므로 서로 독립인 구간 수는 약 (전체 일수 / 구간 길이)개뿐이다.
    """
    import pandas as pd
    c = pd.Series(close).dropna().astype(float)
    c = c[c > 0].sort_index()
    L = max(2, int(round(T * 252)))           # 만기 = 거래일 L일
    n_steps = min(int(n_steps), L)            # 하루에 두 번 이상은 재조정하지 않음
    off = np.round(np.linspace(0, L, n_steps + 1)).astype(int)
    lr = np.diff(np.log(c.values))
    rv = pd.Series(lr).rolling(vol_window).std(ddof=1).to_numpy() * math.sqrt(252)   # rv[j]: j+1일 종가까지
    vals = c.values
    starts = np.arange(vol_window, len(vals) - L, int(step))
    if starts.size == 0:
        return None
    idx = starts[:, None] + off[None, :]
    S = S0 * vals[idx] / vals[starts][:, None]
    vol = rv[idx - 1]
    vol = np.where(np.isfinite(vol), vol, np.nanmedian(rv))
    dates = c.index
    return {"t": np.linspace(0.0, T, n_steps + 1), "S": S, "vol": vol, "block": max(1, L // int(step)),
            "n_steps": n_steps,
            "n_windows": int(starts.size), "n_independent": int(len(vals) // L), "days": L,
            "start": str(dates[starts[0]])[:10], "end": str(dates[min(starts[-1] + L, len(vals) - 1)])[:10],
            "realized_vol": float(np.nanstd(lr, ddof=1) * math.sqrt(252))}
