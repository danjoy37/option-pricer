"""Twenty-session educational option trading simulation."""

from dataclasses import dataclass, field

import numpy as np

from models import bs_delta, bs_price, payoff


DAYS = 20
START_SPOT = 100.0
START_CASH = 10_000.0
MULTIPLIER = 100

CARDS = {
    "불콜 스프레드": ((("call", 100, 1), ("call", 105, -1)), "완만한 상승 · 지급 프리미엄으로 손실 제한"),
    "베어풋 스프레드": ((("put", 100, 1), ("put", 95, -1)), "완만한 하락 · 지급 프리미엄으로 손실 제한"),
    "콜 매수": ((("call", 100, 1),), "상승 · 행사가 위에서 만기 지급액 증가"),
    "풋 매수": ((("put", 100, 1),), "하락 · 행사가 아래에서 만기 지급액 증가"),
    "스트래들": ((("call", 100, 1), ("put", 100, 1)), "큰 움직임 · 양쪽 프리미엄 지급"),
    "스트랭글": ((("call", 105, 1), ("put", 95, 1)), "큰 움직임 · 위아래 행사가 사이에서 만기 지급액 0"),
}

PROFILES = {
    "손실 제한 우선": ("불콜 스프레드", "베어풋 스프레드", "대기"),
    "상승·하락 방향 선택": ("콜 매수", "풋 매수", "대기"),
    "큰 가격 변동에 대비": ("스트래들", "스트랭글", "대기"),
}


@dataclass
class Simulation:
    seed: int
    sigma: float
    fee_bps: float
    dates: tuple
    history: list = field(default_factory=list)
    day: int = 0
    cash: float = START_CASH
    shares: int = 0
    card: str = "대기"
    fees: float = 0.0

    def __post_init__(self):
        if len(self.dates) != DAYS + 1 or self.sigma <= 0 or self.fee_bps < 0:
            raise ValueError("20거래일 일정, 양의 변동성, 0 이상의 거래비용이 필요합니다.")
        rng = np.random.default_rng(self.seed)
        returns = -0.5 * self.sigma**2 / 252 + self.sigma / np.sqrt(252) * rng.standard_normal(DAYS)
        self._spots = START_SPOT * np.exp(np.r_[0.0, np.cumsum(returns)])
        self.initial_card = "대기"
        self.initial_cost = 0.0

    @property
    def spot(self):
        return float(self._spots[self.day])

    def _legs(self, card):
        return () if card == "대기" else CARDS[card][0]

    def _leg_marks(self, card):
        return {(kind, strike): float(bs_price(self.spot, strike, (DAYS - self.day) / 252,
                                                0.0, self.sigma, option=kind)
                                      if self.day < DAYS else payoff(self.spot, strike, kind))
                for kind, strike, _ in self._legs(card)}

    def value(self, card):
        marks = self._leg_marks(card)
        return MULTIPLIER * sum(side * marks[kind, strike] for kind, strike, side in self._legs(card))

    def delta(self):
        if self.day == DAYS:
            return 0.0
        years = (DAYS - self.day) / 252
        return MULTIPLIER * sum(side * bs_delta(self.spot, strike, years, 0.0, self.sigma, option=kind)
                                for kind, strike, side in self._legs(self.card))

    def _trade(self, card, shares):
        old = {(kind, strike): side for kind, strike, side in self._legs(self.card)}
        new = {(kind, strike): side for kind, strike, side in self._legs(card)}
        marks = self._leg_marks(self.card) | self._leg_marks(card)
        turnover = MULTIPLIER * sum(abs(new.get(key, 0) - old.get(key, 0)) * mark
                                    for key, mark in marks.items())
        share_change = shares - self.shares
        fee = (turnover + abs(share_change) * self.spot) * self.fee_bps / 10_000
        self.cash += self.value(self.card) - self.value(card) - share_change * self.spot - fee
        self.fees += fee
        self.card, self.shares = card, shares

    def start(self, card):
        if self.history:
            raise ValueError("이미 시작된 모의투자입니다.")
        self._trade(card, 0)
        self.initial_card = card
        self.initial_cost = START_CASH - self.cash
        self._record(f"{card} 선택")

    def _record(self, action):
        self.history.append({"세션": self.day, "날짜": self.dates[self.day], "주가": self.spot,
                             "옵션 포지션": self.card, "헤지 주식": self.shares, "직전 선택": action,
                             "계좌 가치": self.cash + self.shares * self.spot + self.value(self.card),
                             "누적 거래비용": self.fees})

    def step(self, action, replacement=None):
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
            self.card = "대기"
            self._trade("대기", 0)
            action += " · 만기 정산"
        self._record(action)

    def benchmark_pnl(self):
        if self.day != DAYS:
            raise ValueError("만기 정산 후 비교할 수 있습니다.")
        settlement = MULTIPLIER * sum(
            side * payoff(self.spot, strike, kind)
            for kind, strike, side in self._legs(self.initial_card)
        )
        return float(settlement - self.initial_cost)


def show_paper_trading():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    import pandas as pd
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import streamlit as st

    st.title("20거래일 옵션 모의투자")
    st.caption("가상 주가와 블랙–숄즈 모형 가격을 사용하는 훈련입니다. 옵션 1계약은 100주입니다.")
    key = "paper_trading_simulation"
    sim = st.session_state.get(key)
    if sim is None:
        profile = st.radio("어떤 관점으로 연습할까요?", list(PROFILES), horizontal=True)
        left, middle, right = st.columns(3)
        sigma = left.number_input("가상 시장 연 변동성 (%)", 1.0, 150.0, 25.0)
        fee = middle.number_input("거래비용 (bp)", 0.0, 100.0, 5.0)
        seed = right.number_input("경로 시드", 0, 999_999, 42)
        st.caption("초기 주가 $100 · 자본 $10,000 · 드리프트·금리·배당 0 · 주말만 제외한 20일")
        dates = tuple(pd.bdate_range(datetime.now(ZoneInfo("Asia/Seoul")).date(), periods=DAYS + 1).date)
        for column, card in zip(st.columns(3), PROFILES[profile]):
            with column:
                st.markdown(f"**{card}**")
                st.write(CARDS[card][1] if card in CARDS else "현금으로 시작 · 이후 다른 전략 선택 가능")
                if st.button("이 카드로 시작", key=f"paper_start_{card}"):
                    sim = Simulation(int(seed), sigma / 100, fee, dates)
                    sim.start(card)
                    st.session_state[key] = sim
                    st.rerun()
        return

    st.progress(sim.day / DAYS, text=f"{sim.day} / {DAYS}거래일 · {sim.dates[sim.day]}")
    row = sim.history[-1]
    spot_metric, equity_metric, hedge_metric = st.columns(3)
    spot_metric.metric("가상 주가", f"${sim.spot:,.2f}")
    equity_metric.metric("계좌 가치", f"${row['계좌 가치']:,.2f}")
    hedge_metric.metric("주식 헤지", f"{sim.shares:+d}주")
    if sim.day < DAYS:
        st.write(f"현재 전략 **{sim.card}** · 순델타 **{sim.delta() + sim.shares:+.1f}주 상당**")
        actions = ["유지", "전략 교체"]
        if sim.card != "대기":
            actions.append("델타 헤지")
        if sim.shares:
            actions.append("헤지 청산")
        action = st.radio("오늘 결정", actions, horizontal=True, key=f"paper_action_{sim.day}")
        replacement = None
        if action == "전략 교체":
            replacement = st.selectbox("새 전략", [name for name in (*CARDS, "대기") if name != sim.card],
                                       key=f"paper_card_{sim.day}")
            st.caption("기존 옵션과 주식 헤지를 정리하고 새 전략을 같은 만기로 엽니다.")
        elif action == "델타 헤지":
            st.caption(f"목표 주식 보유량 {(-round(sim.delta())):+d}주 · 이후 주가가 바뀌면 델타도 달라집니다.")
        if st.button("결정 적용하고 다음 거래일", type="primary", key=f"paper_step_{sim.day}"):
            sim.step(action, replacement)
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
    fig.update_xaxes(title_text="경과 거래일", dtick=2, row=2, col=1)
    fig.update_layout(height=470, showlegend=False)
    st.plotly_chart(fig)
    with st.expander("거래일별 기록"):
        st.dataframe(frame.round(2), hide_index=True)
    st.caption("옵션·주식 거래의 명목 금액에 비용을 부과합니다. 주식 공매도와 음수 현금은 허용하며 증거금과 차입 이자는 적용하지 않습니다.")
    if st.button("모의투자 처음부터"):
        del st.session_state[key]
        st.rerun()
