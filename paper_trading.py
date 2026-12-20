"""21-session educational option trading simulation with daily recommendations.

Day 0 offers three randomly drawn strategy cards. From then on, each trading day
offers three choices ranked by the latest price move, the trainee's chosen
profile and the current position, each with the reasons it was suggested.
"""

from dataclasses import dataclass, field

import numpy as np

from models import bs_delta, bs_price, payoff


DAYS = 21  # one month of trading days (252 / 12)
START_SPOT = 100.0
START_CASH = 10_000.0
MULTIPLIER = 100
CASH = "대기"

CARDS = {
    "불콜 스프레드": ((("call", 100, 1), ("call", 105, -1)), "완만한 상승 · 지급 프리미엄으로 손실 제한"),
    "베어풋 스프레드": ((("put", 100, 1), ("put", 95, -1)), "완만한 하락 · 지급 프리미엄으로 손실 제한"),
    "콜 매수": ((("call", 100, 1),), "상승 · 행사가 위에서 만기 지급액 증가"),
    "풋 매수": ((("put", 100, 1),), "하락 · 행사가 아래에서 만기 지급액 증가"),
    "스트래들": ((("call", 100, 1), ("put", 100, 1)), "큰 움직임 · 양쪽 프리미엄 지급"),
    "스트랭글": ((("call", 105, 1), ("put", 95, 1)), "큰 움직임 · 위아래 행사가 사이에서 만기 지급액 0"),
}
CASH_TEXT = "현금으로 쉬기 · 옵션 없이 다음 기회를 기다림"

# direction (+ up / - down) and exposure to big moves of each card
CARD_VIEW = {
    "불콜 스프레드": (0.6, 0.0), "베어풋 스프레드": (-0.6, 0.0),
    "콜 매수": (1.0, 0.0), "풋 매수": (-1.0, 0.0),
    "스트래들": (0.0, 1.0), "스트랭글": (0.0, 0.7), CASH: (0.0, 0.0),
}

# training profiles (named apart from the five regulatory investor types)
PROFILES = {
    "손실 회피형": "최대 손실이 정해진 전략과 헤지를 선호",
    "균형형": "주가 흐름의 방향에 맞춘 전략을 선호",
    "수익 추구형": "적중하면 이익이 크게 늘어나는 전략을 선호",
}
GROUP = {"불콜 스프레드": "spread", "베어풋 스프레드": "spread", "콜 매수": "single", "풋 매수": "single",
         "스트래들": "vol", "스트랭글": "vol", CASH: "cash", "hedge": "hedge"}
PREFERENCE = {
    "손실 회피형": {"spread": 0.6, "single": 0.0, "vol": -0.4, "cash": 0.4, "hedge": 0.6},
    "균형형": {"spread": 0.3, "single": 0.3, "vol": 0.0, "cash": 0.0, "hedge": 0.2},
    "수익 추구형": {"spread": -0.1, "single": 0.6, "vol": 0.5, "cash": -0.4, "hedge": -0.3},
}
PROFILE_REASON = {
    ("손실 회피형", "spread"): "최대 손실이 처음 낸 프리미엄으로 정해져 손실 회피형에 맞음",
    ("손실 회피형", "cash"): "손실 위험 없이 쉬어 갈 수 있어 손실 회피형에 맞음",
    ("손실 회피형", "hedge"): "주가 방향에 따른 손익 흔들림을 줄여 손실 회피형에 맞음",
    ("손실 회피형", "single"): "최대 손실은 프리미엄까지지만 스프레드보다 비쌈",
    ("손실 회피형", "vol"): "프리미엄을 두 번 내서 손실 회피형에는 부담이 큼",
    ("균형형", "spread"): "방향을 맞히면서 비용도 줄이는 절충형 선택",
    ("균형형", "single"): "흐름 방향에 그대로 따라가는 균형형의 기본 선택",
    ("균형형", "vol"): "방향 대신 변동 크기에 거는 선택",
    ("균형형", "cash"): "신호가 약할 때 비용을 아끼는 선택",
    ("균형형", "hedge"): "이익 일부를 지키면서 포지션은 유지",
    ("수익 추구형", "single"): "적중하면 이익이 가장 크게 늘어 수익 추구형에 맞음",
    ("수익 추구형", "vol"): "어느 쪽이든 크게 움직이면 이익이 커져 수익 추구형에 맞음",
    ("수익 추구형", "spread"): "이익 상한이 있어 수익 추구형에는 아쉬울 수 있음",
    ("수익 추구형", "cash"): "기회를 놓칠 수 있어 수익 추구형에는 소극적인 선택",
    ("수익 추구형", "hedge"): "헤지하면 방향 이익도 함께 줄어듦",
}
SWITCH_COST = 0.15  # score handicap for trading instead of keeping


@dataclass
class Recommendation:
    kind: str            # "시작" | "유지" | "교체" | "델타 헤지" | "헤지 청산"
    card: str
    label: str
    score: float
    reasons: list


@dataclass
class Simulation:
    seed: int
    sigma: float
    fee_bps: float
    dates: tuple
    profile: str = "균형형"
    history: list = field(default_factory=list)
    day: int = 0
    cash: float = START_CASH
    shares: int = 0
    card: str = CASH
    fees: float = 0.0

    def __post_init__(self):
        if len(self.dates) != DAYS + 1 or self.sigma <= 0 or self.fee_bps < 0:
            raise ValueError(f"{DAYS}거래일 일정, 양의 변동성, 0 이상의 거래비용이 필요합니다.")
        if self.profile not in PROFILES:
            raise ValueError("알 수 없는 투자 성향입니다.")
        rng = np.random.default_rng(self.seed)
        returns = -0.5 * self.sigma**2 / 252 + self.sigma / np.sqrt(252) * rng.standard_normal(DAYS)
        self._spots = START_SPOT * np.exp(np.r_[0.0, np.cumsum(returns)])
        self.initial_card = CASH
        self.initial_cost = 0.0
        self.entry_equity = START_CASH

    # ---------------------------------------------------------------- state
    @property
    def spot(self):
        return float(self._spots[self.day])

    def _legs(self, card):
        return () if card == CASH else CARDS[card][0]

    def _leg_marks(self, card):
        return {(kind, strike): float(bs_price(self.spot, strike, (DAYS - self.day) / 252,
                                                0.0, self.sigma, option=kind)
                                      if self.day < DAYS else payoff(self.spot, strike, kind))
                for kind, strike, _ in self._legs(card)}

    def value(self, card):
        marks = self._leg_marks(card)
        return MULTIPLIER * sum(side * marks[kind, strike] for kind, strike, side in self._legs(card))

    def equity(self):
        return self.cash + self.shares * self.spot + self.value(self.card)

    def delta(self, card=None):
        if self.day == DAYS:
            return 0.0
        years = (DAYS - self.day) / 252
        return MULTIPLIER * sum(side * bs_delta(self.spot, strike, years, 0.0, self.sigma, option=kind)
                                for kind, strike, side in self._legs(self.card if card is None else card))

    def _fee(self, card, shares):
        old = {(kind, strike): side for kind, strike, side in self._legs(self.card)}
        new = {(kind, strike): side for kind, strike, side in self._legs(card)}
        marks = self._leg_marks(self.card) | self._leg_marks(card)
        turnover = MULTIPLIER * sum(abs(new.get(key, 0) - old.get(key, 0)) * mark
                                    for key, mark in marks.items())
        return (turnover + abs(shares - self.shares) * self.spot) * self.fee_bps / 10_000

    def _trade(self, card, shares):
        fee = self._fee(card, shares)
        share_change = shares - self.shares
        self.cash += self.value(self.card) - self.value(card) - share_change * self.spot - fee
        self.fees += fee
        if card != self.card:
            self.entry_equity = self.cash + shares * self.spot + self.value(card)
        self.card, self.shares = card, shares

    def _record(self, action, reason=""):
        self.history.append({"세션": self.day, "날짜": self.dates[self.day], "주가": self.spot,
                             "옵션 포지션": self.card, "헤지 주식": self.shares, "직전 선택": action,
                             "선택 이유": reason, "계좌 가치": self.equity(), "누적 거래비용": self.fees})

    # ---------------------------------------------------------------- actions
    def start(self, card, reason=""):
        if self.history:
            raise ValueError("이미 시작된 모의투자입니다.")
        self._trade(card, 0)
        self.initial_card = card
        self.initial_cost = START_CASH - self.cash
        self.entry_equity = self.equity()
        self._record(f"{card} 선택", reason)

    def step(self, action, replacement=None, reason=""):
        if not self.history or self.day >= DAYS:
            raise ValueError("진행 중인 모의투자가 필요합니다.")
        if action == "전략 교체":
            if replacement == self.card:
                raise ValueError("다른 전략을 선택하세요.")
            self._trade(replacement, 0)
            action = f"{replacement}로 교체 · 기존 헤지 청산"
        elif action == "델타 헤지":
            self._trade(self.card, -round(self.delta()))
        elif action == "헤지 청산":
            self._trade(self.card, 0)
        elif action != "유지":
            raise ValueError("알 수 없는 선택입니다.")
        self.day += 1
        if self.day == DAYS:
            self.cash += self.value(self.card)
            self.card = CASH
            self._trade(CASH, 0)
            action += " · 만기 정산"
        self._record(action, reason)

    def choose(self, rec):
        """Apply one of today's recommendations and move to the next day."""
        reason = " / ".join(rec.reasons)
        if rec.kind == "시작":
            self.start(rec.card, reason)
            self.day += 1          # the market moves before the first daily recommendation
            self._record("첫 전략 보유")
        elif rec.kind == "교체":
            self.step("전략 교체", rec.card, reason)
        else:
            self.step(rec.kind, reason=reason)

    def benchmark_pnl(self):
        if self.day != DAYS:
            raise ValueError("만기 정산 후 비교할 수 있습니다.")
        settlement = MULTIPLIER * sum(
            side * payoff(self.spot, strike, kind)
            for kind, strike, side in self._legs(self.initial_card)
        )
        return float(settlement - self.initial_cost)

    # ---------------------------------------------------------------- signals
    def market(self):
        """Latest move measured in units of the usual daily move."""
        daily = self.sigma / np.sqrt(252)
        if self.day == 0:
            return {"today": 0.0, "z": 0.0, "lookback": 0, "recent": 0.0, "trend": 0.0, "daily": daily}
        today = float(np.log(self._spots[self.day] / self._spots[self.day - 1]))
        k = min(self.day, 5)
        recent = float(np.log(self._spots[self.day] / self._spots[self.day - k]))
        z = today / daily
        trend = float(np.clip(0.5 * z + 0.5 * recent / (daily * np.sqrt(k)), -3, 3))
        return {"today": today, "z": z, "lookback": k, "recent": recent, "trend": trend, "daily": daily}

    def market_text(self):
        m = self.market()
        if self.day == 0:
            return "첫날이라 아직 주가 움직임이 없습니다."
        size = abs(m["z"])
        word = "보합" if abs(m["today"]) < 0.0005 else "상승" if m["today"] > 0 else "하락"
        feel = "평소보다 큰 움직임" if size >= 1.5 else "평소 수준의 움직임" if size >= 0.5 else "작은 움직임"
        return (f"오늘 주가 {np.expm1(m['today']):+.1%} {word} ({feel} · 평소 하루 변동 ±{m['daily']:.1%}의 "
                f"{size:.1f}배), 최근 {m['lookback']}거래일 {np.expm1(m['recent']):+.1%}.")

    # ---------------------------------------------------------------- recommendations
    def first_picks(self, n=3):
        rng = np.random.default_rng(self.seed + 1)
        names = list(CARDS) + [CASH]
        picks = rng.choice(len(names), size=n, replace=False)
        out = []
        for i in picks:
            card = names[int(i)]
            out.append(Recommendation("시작", card, f"{card}로 시작", 0.0, [
                CARDS[card][1] if card in CARDS else CASH_TEXT,
                "첫날은 주가 신호가 없어 무작위로 고른 추천",
                PROFILE_REASON[(self.profile, GROUP[card])],
            ]))
        return out

    def _fit(self, card, m, days_left):
        direction, vol = CARD_VIEW[card]
        fit = 0.5 * direction * m["trend"] + 0.5 * vol * (abs(m["z"]) - 1.0)
        if card != CASH and days_left <= 5:
            fit -= 0.3 * (1.0 if vol else 0.5)  # time value melts fast near expiry
        return fit

    def _market_reason(self, card, m, days_left):
        direction, vol = CARD_VIEW[card]
        trend, size = m["trend"], abs(m["z"])
        if card == CASH:
            if abs(trend) < 0.5 and size < 1.0:
                return "방향 신호가 약해 현금으로 쉬면 시간가치 손실과 비용을 피함"
            return "흐름이 있지만 옵션 없이 지켜보며 다음 기회를 기다림"
        if vol:
            if size >= 1.3:
                return "오늘처럼 크게 움직이는 장에서는 위아래 어느 쪽이든 이익이 날 수 있음"
            return "주가가 잠잠하면 프리미엄(시간가치)만 줄어들 수 있음"
        if np.sign(direction) * trend >= 0.5:
            side = "상승" if trend > 0 else "하락"
            return f"최근 {side} 흐름이 이어지면 이익이 나는 방향"
        if np.sign(direction) * trend <= -0.5:
            return "지금 흐름과 반대 방향이라 반전을 기대하는 선택"
        return "방향 신호가 약해 큰 이익을 기대하긴 어려움"

    def recommend(self, n=3):
        """Three choices for today, each with the reasons it is suggested."""
        if self.day >= DAYS:
            return []
        if not self.history:
            return self.first_picks(n)
        m = self.market()
        days_left = DAYS - self.day
        prefs = PREFERENCE[self.profile]
        pnl = self.equity() - self.entry_equity
        tail = [f"만기까지 {days_left}거래일 · 시간가치 감소가 빨라짐"] if days_left <= 5 else []
        recs = []

        cur = self.card
        keep_score = self._fit(cur, m, days_left) + prefs[GROUP[cur]] + 0.15
        keep_reasons = [self._market_reason(cur, m, days_left)]
        if cur == CASH:
            label = "현금 대기 유지"
        else:
            label = f"{cur} 유지"
            keep_reasons.insert(0, f"현재 {cur} 진입 후 {pnl:+,.0f}달러 · 그대로 두면 거래비용 없음")
            if pnl > 0 and self._fit(cur, m, days_left) > 0:
                keep_score += 0.2
        recs.append(Recommendation("유지", cur, label, keep_score,
                                   keep_reasons + [PROFILE_REASON[(self.profile, GROUP[cur])]] + tail))

        for card in [*CARDS, CASH]:
            if card == cur:
                continue
            fee = self._fee(card, 0)
            score = self._fit(card, m, days_left) + prefs[GROUP[card]] - SWITCH_COST
            first = (f"{cur} 정리 후 진입" if cur != CASH else "현금에서 진입") + f" · 예상 거래비용 약 ${fee:,.2f}"
            label = "현금으로 정리" if card == CASH else f"{card}로 교체"
            recs.append(Recommendation("교체", card, label, score, [
                first, self._market_reason(card, m, days_left),
                PROFILE_REASON[(self.profile, GROUP[card])]] + tail))

        net = self.delta() + self.shares
        if cur != CASH and abs(net) >= 10:
            against = net * m["trend"] < 0
            score = prefs["hedge"] + 0.3 * min(abs(m["z"]), 3) + (0.3 if against else 0.0) - SWITCH_COST
            target = -round(self.delta())
            reasons = [f"현재 순델타 {net:+.0f}주: 주가가 1달러 오르면 계좌가 약 {abs(net):.0f}달러 "
                       + ("늘어남" if net > 0 else "줄어듦"),
                       f"주식 {target:+d}주로 방향 위험을 줄임" +
                       (" · 지금 흐름이 포지션에 불리함" if against else ""),
                       PROFILE_REASON[(self.profile, "hedge")]]
            recs.append(Recommendation("델타 헤지", cur, f"{cur} + 델타 헤지", score, reasons + tail))
        if self.shares:
            option_delta = self.delta()
            helping = option_delta * m["trend"] > 0
            score = 0.2 - prefs["hedge"] + (0.3 if helping else 0.0) - SWITCH_COST
            recs.append(Recommendation("헤지 청산", cur, "헤지 청산", score, [
                f"헤지 주식 {self.shares:+d}주가 옵션의 방향 손익을 상쇄하는 중",
                "청산하면 옵션의 방향 이익을 다시 온전히 받음" + (" · 지금 흐름이 옵션에 유리함" if helping else ""),
                PROFILE_REASON[(self.profile, "hedge")]] + tail))

        recs.sort(key=lambda r: r.score, reverse=True)
        return recs[:n]


def show_paper_trading():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    import pandas as pd
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import streamlit as st

    st.title(f"{DAYS}거래일 옵션 모의투자")
    st.caption("가상 주가와 블랙–숄즈 모형 가격을 사용하는 훈련입니다. 옵션 1계약은 100주입니다. "
               "매일 주가 변화·투자 성향·현재 포지션에 맞춘 3가지 추천 중 하나를 고릅니다.")
    key = "paper_trading_simulation"
    sim = st.session_state.get(key)

    def show_choices(recs, button_text, day_key):
        cols = st.columns(len(recs))
        for rank, (col, rec) in enumerate(zip(cols, recs), start=1):
            with col:
                with st.container(border=True):
                    st.markdown(f"**{rank}. {rec.label}**")
                    for reason in rec.reasons:
                        st.write(f"- {reason}")
                    if st.button(button_text, key=f"paper_pick_{day_key}_{rank}", use_container_width=True):
                        return rec
        return None

    if sim is None:
        profile = st.radio("훈련용 투자 성향", list(PROFILES), index=1, horizontal=True,
                           captions=list(PROFILES.values()))
        left, middle, right = st.columns(3)
        sigma = left.number_input("가상 시장 연 변동성 (%)", 1.0, 150.0, 25.0)
        fee = middle.number_input("거래비용 (bp)", 0.0, 100.0, 5.0)
        seed = right.number_input("경로 시드", 0, 999_999, 2026)
        st.caption(f"초기 주가 $100 · 자본 $10,000 · 드리프트·금리·배당 0 · 주말만 제외한 {DAYS}거래일(1개월) · "
                   "성향은 추천 순서에만 쓰이며 실제 투자성향 진단을 대신하지 않습니다.")
        dates = tuple(pd.bdate_range(datetime.now(ZoneInfo("Asia/Seoul")).date(), periods=DAYS + 1).date)
        draft = Simulation(int(seed), sigma / 100, fee, dates, profile)
        st.subheader("첫 전략 고르기")
        st.write(draft.market_text() + " 무작위로 뽑은 3가지 중 하나로 시작하세요.")
        picked = show_choices(draft.first_picks(), "이 전략으로 시작", "start")
        if picked is not None:
            draft.choose(picked)
            st.session_state[key] = draft
            st.rerun()
        return

    st.progress(sim.day / DAYS, text=f"{sim.day} / {DAYS}거래일 · {sim.dates[sim.day]} · 성향 {sim.profile}")
    row = sim.history[-1]
    spot_metric, equity_metric, hedge_metric = st.columns(3)
    spot_metric.metric("가상 주가", f"${sim.spot:,.2f}",
                       f"{sim.spot / sim.history[-2]['주가'] - 1:+.2%}" if len(sim.history) > 1 else None)
    equity_metric.metric("계좌 가치", f"${row['계좌 가치']:,.2f}")
    hedge_metric.metric("주식 헤지", f"{sim.shares:+d}주")
    if sim.day < DAYS:
        st.write(f"현재 전략 **{sim.card}** · 순델타 **{sim.delta() + sim.shares:+.1f}주 상당**")
        st.info(sim.market_text())
        st.markdown("**오늘의 추천 3가지** (점수 순)")
        picked = show_choices(sim.recommend(), "이걸로 하고 다음 거래일", sim.day)
        if picked is not None:
            sim.choose(picked)
            st.rerun()
    else:
        pnl = sim.cash - START_CASH
        bench = sim.benchmark_pnl()
        maximum = START_CASH
        drawdown = 0.0
        for entry in sim.history:
            maximum = max(maximum, entry["계좌 가치"])
            drawdown = max(drawdown, 1 - entry["계좌 가치"] / maximum)
        st.subheader("만기 정산 결과")
        total, comparison, risk = st.columns(3)
        total.metric("최종 순손익", f"${pnl:+,.2f}", f"{pnl / START_CASH:+.2%}")
        comparison.metric("첫 전략을 유지했을 때", f"${bench:+,.2f}")
        risk.metric("일별 최대 낙폭", f"{drawdown:.2%}")
        st.caption(f"누적 거래비용 ${sim.fees:,.2f} · 비교 전략은 동일한 주가 경로에서 헤지 없이 만기까지 보유")

    frame = pd.DataFrame(sim.history)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10)
    fig.add_trace(go.Scatter(x=frame["세션"], y=frame["주가"], name="가상 주가", mode="lines+markers"), row=1, col=1)
    fig.add_trace(go.Scatter(x=frame["세션"], y=frame["계좌 가치"], name="계좌 가치", mode="lines+markers"), row=2, col=1)
    fig.update_yaxes(title_text="주가 (USD)", row=1, col=1)
    fig.update_yaxes(title_text="계좌 (USD)", row=2, col=1)
    fig.update_xaxes(title_text="경과 거래일", dtick=3, row=2, col=1)
    fig.update_layout(height=470, showlegend=False)
    st.plotly_chart(fig)
    with st.expander("거래일별 기록 (선택과 이유)"):
        st.dataframe(frame.round(2), hide_index=True)
    st.caption("옵션·주식 거래의 명목 금액에 비용을 부과합니다. 주식 공매도와 음수 현금은 허용하며 증거금과 차입 이자는 적용하지 않습니다. "
               "추천은 규칙 기반 점수(주가 흐름 적합도 + 성향 선호 + 현재 포지션)이며 투자 권유가 아닙니다.")
    if st.button("모의투자 처음부터"):
        del st.session_state[key]
        st.rerun()
