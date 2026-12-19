"""Defined-risk, two-leg option scenarios using the displayed bid and ask."""

from itertools import combinations
import math

import numpy as np

from models import payoff


def scenario_profit(terminal, legs, debit):
    return sum(side * payoff(terminal, strike, right) for right, strike, side in legs) - debit


DIRECTION = {"매수 스트래들": 0, "매수 스트랭글": 0, "불 콜 스프레드": 1, "베어 풋 스프레드": -1}
SORT_KEYS = {
    "scenario": lambda r: (-r["scenario"], -r["volume"], r["spread_width"], r["debit"]),
    "loss_prob": lambda r: (r["loss_prob"], -r["cvar5"], -r["scenario"]),
    "tail": lambda r: (-r["cvar5"], r["loss_prob"], -r["scenario"]),
}


def heston_terminal(S, T, r, q, hp, n_paths=50_000, n_steps=60, seed=0):
    """헤스톤 위험중립 만기 주가 표본(Euler, full truncation). 메모리는 경로 수에만 비례한다."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    lnS = np.full(n_paths, np.log(S))
    v = np.full(n_paths, hp["v0"])
    rho = hp["rho"]
    for _ in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = rho * z1 + np.sqrt(1 - rho**2) * rng.standard_normal(n_paths)
        vp = np.maximum(v, 0.0)
        lnS += (r - q - 0.5 * vp) * dt + np.sqrt(vp * dt) * z1
        v = v + hp["kappa"] * (hp["theta"] - vp) * dt + hp["xi"] * np.sqrt(vp * dt) * z2
    return np.exp(lnS)


def risk_metrics(legs, debit, terminal, tail=0.05):
    """만기 주가 표본에서 손실 확률, 최악 tail 평균 손익, 평균 손익(1주당)."""
    pnl = np.sort(scenario_profit(np.asarray(terminal, float), legs, debit))
    n_tail = max(int(len(pnl) * tail), 1)
    return {"loss_prob": float(np.mean(pnl < 0)), "cvar5": float(pnl[:n_tail].mean()), "mean_pnl": float(pnl.mean())}


def rank_strategies(quotes, spot, target, min_volume, loss_limit, terminal=None, sort_by="scenario"):
    """후보 전략을 만들어 sort_by 기준으로 정렬하고, 전략 이름마다 가장 앞선 하나만 남긴다.

    terminal(만기 주가 표본)을 주면 손실 확률·최악 5% 평균 손익을 함께 계산한다.
    sort_by: "scenario"(가정 주가 한 점의 손익), "loss_prob"(손실 확률), "tail"(최악 5% 평균 손익).
    """
    if sort_by != "scenario" and terminal is None:
        raise ValueError("위험 지표로 정렬하려면 만기 주가 표본이 필요합니다.")
    books = {"call": {}, "put": {}}
    for strike, right, bid, ask, volume in quotes[
        ["K", "권리", "매수호가", "매도호가", "거래량"]
    ].itertuples(index=False, name=None):
        if (right not in books or not all(map(math.isfinite, (strike, bid, ask)))
                or not (0 < strike and 0 <= bid <= ask and ask > 0)):
            continue
        volume = volume if math.isfinite(volume) and volume >= 0 else 0
        if volume < min_volume:
            continue
        if strike not in books[right] or volume > books[right][strike][2]:
            books[right][strike] = (bid, ask, volume)

    calls, puts = books["call"], books["put"]
    common = sorted(calls.keys() & puts.keys(), key=lambda k: (abs(k - spot), k))
    above = sorted(k for k in calls if k > spot)
    below = sorted((k for k in puts if k < spot), reverse=True)
    candidates = [
        ("매수 스트래들", (("put", k, 1), ("call", k, 1))) for k in common[:3]
    ]
    candidates.extend(
        ("매수 스트랭글", (("put", p, 1), ("call", c, 1)))
        for p in below[:6] for c in above[:6]
    )
    for right, name in (("call", "불 콜 스프레드"), ("put", "베어 풋 스프레드")):
        strikes = sorted(sorted(books[right], key=lambda k: (abs(k - spot), k))[:12])
        for lower, upper in combinations(strikes, 2):
            buy, sell = (lower, upper) if right == "call" else (upper, lower)
            candidates.append((name, ((right, buy, 1), (right, sell, -1))))

    results = []
    for name, legs in candidates:
        quotes_used = [books[right][strike] for right, strike, _ in legs]
        if any(side < 0 and bid <= 0 for (_, _, side), (bid, _, _) in zip(legs, quotes_used)):
            continue
        debit = sum(ask if side > 0 else -bid for (_, _, side), (bid, ask, _) in zip(legs, quotes_used))
        spread = legs[1][2] < 0
        width = abs(legs[0][1] - legs[1][1])
        if not 0 < debit <= loss_limit or (spread and debit >= width):
            continue
        if spread:
            right, buy, _ = legs[0]
            crossings = (buy + debit,) if right == "call" else (buy - debit,)
        else:
            crossings = tuple(x for x in (legs[0][1] - debit, legs[1][1] + debit) if x >= 0)
        results.append({
            "name": name, "legs": legs, "quotes": quotes_used, "debit": float(debit),
            "break_even": crossings, "max_gain": float(width - debit) if spread else None,
            "scenario": float(scenario_profit(target, legs, debit)),
            "volume": int(min(v for _, _, v in quotes_used)),
            "spread_width": float(sum(ask - bid for bid, ask, _ in quotes_used)),
        })
    if terminal is not None:
        for row in results:
            row.update(risk_metrics(row["legs"], row["debit"], terminal))
    results.sort(key=SORT_KEYS[sort_by])
    best_by_name = {}
    for row in results:
        best_by_name.setdefault(row["name"], row)
    return list(best_by_name.values())
