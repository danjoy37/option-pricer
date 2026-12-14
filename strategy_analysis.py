"""Defined-risk, two-leg option scenarios using the displayed bid and ask."""

from itertools import combinations
import math

import numpy as np

from models import payoff


def scenario_profit(terminal, legs, debit):
    return sum(side * payoff(terminal, strike, right) for right, strike, side in legs) - debit


def rank_strategies(quotes, spot, target, min_volume, loss_limit):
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
    results.sort(key=lambda row: (-row["scenario"], -row["volume"], row["spread_width"], row["debit"]))
    best_by_name = {}
    for row in results:
        best_by_name.setdefault(row["name"], row)
    return list(best_by_name.values())
