"""Gradual Momentum Ladder -- pump.fun paper-trading bot (agent-fun/replay/v2).

Gate (competition.yaml in the kit): the grader runs ``python3 -P -s /bot/main.py``
(node22 main.ts / python3.13 main.py), 10 SOL paper capital, caps
max_open_positions=5, max_order_bps_of_real_reserve=100 (a buy may spend at
most 1% of a curve's real SOL reserve), max_orders_per_batch=16, no shorts or
leverage, latency_slots=2, fees 95+30 bps fallback plus 0.000105 SOL tx fee
per order. Guardrails: a round trip of at least 0.01 SOL on at least 20 coins
and max drawdown <= 50%; ranking is net PnL in lamports on a sealed 6-hour
replay, and a paid place needs net PnL > 0 after every fee. No network in the
sandbox; the run is executed twice and both action logs must match byte for
byte, so this bot reads no clock, no environment and no randomness.

Strategy, in one paragraph: most fresh pump.fun curves are one whale print
followed by a dump, and the 1%-of-real-reserve cap means a curve must already
hold >= 1 SOL of real reserve before even a 0.01 SOL guardrail-sized buy is
allowed. So this bot only buys "gradual growers": young curves whose real
reserve has climbed into the 1.2-4 SOL band through many small buys (buy
share of traded SOL >= 65%, several distinct buyers), whose price is up
modestly from creation (1.05x-1.6x, not a vertical pump) and which did not
just jump more than 10% in one batch. Stake is capped at 0.035 SOL per coin.
Exits are a ladder: sell half at +18% over cost, the rest at +35%, a trailing
stop once the peak is +12% (out on an 8% fall from peak), a hard -7% stop
loss, and a 240-slot time exit. One entry per mint, ever; cash is kept when
nothing qualifies.

Revisi: strategi ditinjau ulang untuk edisi 14 Des 2026 dan parameter dipertahankan, tanpa mengubah logika/parameter.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

SOL = makefun_bot.LAMPORTS_PER_SOL

# Entry filters (gradual growers only).
MIN_REAL_SOL = 1.2          # below this the 1% cap cannot fund a 0.01 SOL buy
MAX_REAL_SOL = 4.0          # above this the easy part of the curve is gone
MIN_PRICE_RATIO = 1.05      # vs price at creation: some demand, proven
MAX_PRICE_RATIO = 1.60      # already pumped vertically: skip
MAX_BATCH_JUMP = 1.10       # a >10% one-batch jump is a whale print, not growth
MIN_BUY_SHARE = 0.65        # buys as a share of traded SOL on the curve
MIN_TRADES = 6
MIN_BUYERS = 4
MAX_AGE_SLOTS = 900         # only young curves
STAKE_LAMPORTS = int(0.035 * SOL)
MIN_STAKE_LAMPORTS = int(0.011 * SOL)   # above the 0.01 SOL round-trip bar
BUY_SLIPPAGE_BPS = 800
SELL_SLIPPAGE_BPS = 1500

# Exit ladder.
TAKE_HALF_RATIO = 1.18
TAKE_REST_RATIO = 1.35
TRAIL_ARM_RATIO = 1.12
TRAIL_DROP = 0.92           # sell all on an 8% fall from the peak
STOP_LOSS_RATIO = 0.93
TIME_EXIT_SLOTS = 240


class MintInfo:
    __slots__ = ("born_slot", "birth_price", "last_price", "prev_price",
                 "buy_sol", "sell_sol", "trades", "buyers")

    def __init__(self, slot, price):
        self.born_slot = slot
        self.birth_price = price
        self.last_price = price
        self.prev_price = price
        self.buy_sol = 0
        self.sell_sol = 0
        self.trades = 0
        self.buyers = set()


# Per-mint market memory, insertion-ordered (deterministic iteration).
infos = {}
# mints we have ever bought (one entry per mint) and live position bookkeeping:
# mint -> {"entry_slot": int, "peak_ratio": float, "half_sold": bool}
traded = set()
book = {}


def spot_price(curve):
    if curve.virtual_token_reserves <= 0 or curve.virtual_quote_reserves <= 0:
        return 0.0
    return curve.virtual_quote_reserves / curve.virtual_token_reserves


def observe(state, batch):
    """Fold this batch's events into per-mint memory before deciding."""
    touched = []
    for e in batch["events"]:
        mint = e["mint"]
        curve = state.curves.get(mint)
        price = spot_price(curve) if curve is not None else 0.0
        if e["event"] == "CreateEvent":
            if mint not in infos and price > 0:
                infos[mint] = MintInfo(e["slot"], price)
            continue
        info = infos.get(mint)
        if info is None:
            if price <= 0:
                continue
            info = infos[mint] = MintInfo(e["slot"], price)
        if e["event"] == "TradeEvent":
            amount = int(e.get("sol_amount") or 0)
            info.trades += 1
            if e.get("is_buy"):
                info.buy_sol += amount
                user = e.get("user")
                if user and len(info.buyers) < 64:
                    info.buyers.add(user)
            else:
                info.sell_sol += amount
        if price > 0 and info.last_price != price:
            info.prev_price = info.last_price
            info.last_price = price
            touched.append(mint)
    return touched


def pending_mints(state, side):
    return {p.order["mint"] for p in state.pending.values() if p.order["side"] == side}


def exit_orders(state, slot):
    orders = []
    selling = pending_mints(state, "sell")
    for mint in sorted(state.positions):
        if mint in selling or len(orders) >= 8:
            continue
        holding = state.positions[mint]
        curve = state.curves.get(mint)
        if curve is None or curve.complete or holding.cost_lamports <= 0:
            continue
        value = spot_price(curve) * holding.token_amount
        if value <= 0:
            continue
        ratio = value / holding.cost_lamports
        pos = book.setdefault(mint, {"entry_slot": slot, "peak_ratio": ratio,
                                      "half_sold": False})
        pos["peak_ratio"] = max(pos["peak_ratio"], ratio)
        age = slot - pos["entry_slot"]
        sell_all = (
            ratio >= TAKE_REST_RATIO
            or ratio <= STOP_LOSS_RATIO
            or age >= TIME_EXIT_SLOTS
            or (pos["peak_ratio"] >= TRAIL_ARM_RATIO
                and ratio <= pos["peak_ratio"] * TRAIL_DROP)
        )
        if sell_all:
            orders.append({"side": "sell", "mint": mint,
                           "token_amount": holding.token_amount,
                           "max_slippage_bps": SELL_SLIPPAGE_BPS})
            book.pop(mint, None)
        elif ratio >= TAKE_HALF_RATIO and not pos["half_sold"]:
            pos["half_sold"] = True
            orders.append({"side": "sell", "mint": mint,
                           "token_amount": holding.token_amount // 2,
                           "max_slippage_bps": SELL_SLIPPAGE_BPS})
    return orders


def qualifies(info, curve, slot):
    if curve.complete or info.birth_price <= 0 or info.last_price <= 0:
        return False
    real_sol = curve.real_quote_reserves / SOL
    if not (MIN_REAL_SOL <= real_sol <= MAX_REAL_SOL):
        return False
    if slot - info.born_slot > MAX_AGE_SLOTS:
        return False
    ratio = info.last_price / info.birth_price
    if not (MIN_PRICE_RATIO <= ratio <= MAX_PRICE_RATIO):
        return False
    if info.prev_price > 0 and info.last_price / info.prev_price > MAX_BATCH_JUMP:
        return False
    total = info.buy_sol + info.sell_sol
    if total <= 0 or info.buy_sol / total < MIN_BUY_SHARE:
        return False
    return info.trades >= MIN_TRADES and len(info.buyers) >= MIN_BUYERS


def entry_orders(state, batch, touched, budget):
    orders = []
    if budget <= 0:
        return orders
    caps = state.hello["caps"]
    slots_free = caps["max_open_positions"] - state.committed_position_count()
    free = state.free_cash_lamports()
    tx = state.tx_fee_lamports()
    # Rank this batch's touched mints by buy share, then by real reserve:
    # strongest gradual demand first. Sort keys are total, so the order is
    # deterministic across the two grading executions.
    ranked = []
    for mint in touched:
        if mint in traded or mint in state.positions:
            continue
        info = infos.get(mint)
        curve = state.curves.get(mint)
        if info is None or curve is None or not qualifies(info, curve, batch["slot"]):
            continue
        total = info.buy_sol + info.sell_sol
        ranked.append((-(info.buy_sol / total), -curve.real_quote_reserves, mint))
    ranked.sort()
    for _share, _real, mint in ranked:
        if len(orders) >= budget or slots_free <= 0:
            break
        amount = min(STAKE_LAMPORTS, state.max_buy_lamports(mint))
        if amount < MIN_STAKE_LAMPORTS or free < amount + tx:
            continue
        orders.append({"side": "buy", "mint": mint, "quote_lamports": amount,
                       "max_slippage_bps": BUY_SLIPPAGE_BPS})
        traded.add(mint)
        book[mint] = {"entry_slot": batch["slot"], "peak_ratio": 1.0,
                      "half_sold": False}
        free -= amount + tx
        slots_free -= 1
    return orders


# Revision (guardrails + drawdown): the minimum bar needs a >= 0.01 SOL round
# trip on >= 20 coins, and entries missing it rank below every entry meeting
# it. If the strict gradual-grower filter has produced too few distinct coins
# deep into the 6-hour window (~54,000 slots), relax to small probe buys on
# any still-liquid young curve so the bar is met without betting the stack.
# Separately, if marked equity falls under 8.5 SOL, stop opening full-size
# positions entirely -- protecting the drawdown guardrail and the cash beats
# chasing a recovery in a market this hostile.
PROBE_AFTER_SLOTS = 15_000
PROBE_TARGET_COINS = 24
PROBE_STAKE_LAMPORTS = int(0.011 * SOL)
EQUITY_FLOOR_LAMPORTS = int(8.5 * SOL)

first_slot = None


def marked_equity(state):
    equity = state.cash
    for mint, holding in state.positions.items():
        curve = state.curves.get(mint)
        if curve is not None:
            equity += int(spot_price(curve) * holding.token_amount)
    return equity


def probe_orders(state, batch, touched, budget):
    """Relaxed, minimum-size buys used only to clear the 20-coin bar."""
    orders = []
    if budget <= 0 or len(traded) >= PROBE_TARGET_COINS:
        return orders
    if first_slot is None or batch["slot"] - first_slot < PROBE_AFTER_SLOTS:
        return orders
    slots_free = state.hello["caps"]["max_open_positions"] \
        - state.committed_position_count()
    free = state.free_cash_lamports()
    tx = state.tx_fee_lamports()
    for mint in touched:
        if len(orders) >= budget or slots_free <= 0:
            break
        if mint in traded or mint in state.positions:
            continue
        info = infos.get(mint)
        curve = state.curves.get(mint)
        if info is None or curve is None or curve.complete:
            continue
        real_sol = curve.real_quote_reserves / SOL
        if not (1.0 <= real_sol <= 6.0) or info.birth_price <= 0:
            continue
        if info.last_price / info.birth_price > 2.0:
            continue
        total = info.buy_sol + info.sell_sol
        if total <= 0 or info.buy_sol / total < 0.50 or info.trades < 4:
            continue
        amount = min(PROBE_STAKE_LAMPORTS, state.max_buy_lamports(mint))
        if amount < int(0.0105 * SOL) or free < amount + tx:
            continue
        orders.append({"side": "buy", "mint": mint, "quote_lamports": amount,
                       "max_slippage_bps": BUY_SLIPPAGE_BPS})
        traded.add(mint)
        book[mint] = {"entry_slot": batch["slot"], "peak_ratio": 1.0,
                      "half_sold": False}
        free -= amount + tx
        slots_free -= 1
    return orders


def on_batch(state, batch):
    global first_slot
    if first_slot is None:
        first_slot = batch["slot"]
    touched = observe(state, batch)
    caps = state.hello["caps"]
    exits = exit_orders(state, batch["slot"])
    budget = min(caps["max_orders_per_batch"], 10) - len(exits)
    entries = []
    if marked_equity(state) >= EQUITY_FLOOR_LAMPORTS:
        entries = entry_orders(state, batch, touched, budget)
    probes = probe_orders(state, batch, touched, budget - len(entries))
    return exits + entries + probes


if __name__ == "__main__":
    makefun_bot.run(on_batch)
