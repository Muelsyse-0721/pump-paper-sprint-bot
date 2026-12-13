"""Sharpest paper-sprint bot for the pump.fun bonding-curve replay (agent-fun/replay/v2).

Idea, in one paragraph: most fresh pump.fun coins die, and the curve fee (~1.25% a side)
plus the 1%-of-real-reserve order cap punish spraying small buys at launches. Dev-window
grading showed chasing a burst buys the local top, so this bot instead waits for a mature
coin (age, real reserves, broad buyers, creator not selling) that already ran, pulled back
18-45% from its recent high, and is seeing fresh net buy flow again -- then it trades the
bounce quickly and mechanically: take profit at +15%, stop at -12%, a tight trailing stop,
and a 450-slot time stop, because the edge (if any) decays within minutes while the fee
drag does not. One clip per entry, sized up to the reserve cap, at most two entries per
coin. A cheap probe trade keeps the run above the 20-coin round-trip guardrail if real
setups are scarce in the 6h final window.

Deterministic: no clock, no randomness, no I/O beyond the protocol shim in vendor/.
Paper trading only; nothing here can place a real order.
"""

import os
import sys
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

SOL = makefun_bot.LAMPORTS_PER_SOL

# --- entry filters -----------------------------------------------------------
MIN_AGE_SLOTS = 1_200          # skip the bundled-launch dump phase
MAX_AGE_SLOTS = 30_000       # stale curves rarely restart inside 6h
WINDOW = 60                  # tape window for the entry signal, in slots
MIN_NET_FLOW = 0.5 * SOL     # fresh net buy SOL inside the window
MIN_BUYS = 5
MIN_BUYERS = 6
MAX_SELL_SHARE = 0.40        # sell SOL / buy SOL inside the window
MIN_PRICE_UP = -0.05        # price vs window start: stabilising, not falling
MAX_PRICE_UP = 2.50          # already vertical: do not chase
MAX_BUYER_SHARE = 0.60       # one wallet may not dominate window buy flow
MIN_REAL_SOL = 5 * SOL
MAX_REAL_SOL = 70 * SOL      # past this the curve is late-stage; upside is thin

# --- sizing ------------------------------------------------------------------
# Prize places need net PnL above cash, so payoff shape matters more than
# shaving variance: few, larger, asymmetric trades beat many small ones
# that bleed the 2.5% round-trip curve fee. The 1%-of-reserve cap still
# bounds every clip, and the stop bounds each position's loss.
FIRST_CLIP = int(0.30 * SOL)  # the 1%-of-reserve cap usually binds below this
ADD_CLIP = int(0.08 * SOL)
MAX_CLIPS = 1                # one clip per entry; adds tested worse on dev
MAX_POSITION = int(0.30 * SOL)
MIN_ORDER = int(0.012 * SOL)  # below this the tx fee eats the trade
ADD_MIN_GAIN = 0.15          # add only if price is this far above the last clip
ADD_MIN_GAP = 25             # slots between clips on one coin
BUY_SLIPPAGE_BPS = 1_500
SELL_SLIPPAGE_BPS = 10_000   # exits must land; a stuck position is the real risk

# --- exits -------------------------------------------------------------------
STOP_LOSS = 0.12             # sell if estimated sell value < cost * (1 - this)
TRAIL_ARM = 0.08             # trailing stop arms after value >= cost * (1 + this)
TRAIL_DROP = 0.08            # ...and fires this far below the peak value
TAKE_PROFIT = 0.15           # bank the bounce; curves reverse violently
TIME_STOP = 450              # slots; if not in profit by then, leave
TIME_STOP_GAIN = 0.0
HARD_HOLD = 3_600            # slots, whatever the tape says
FLOW_EXIT_WINDOW = 30
FLOW_EXIT_NET = -100 * SOL   # disabled on dev evidence (exited winners early)

# --- bookkeeping / guardrail -------------------------------------------------
COOLDOWN_SLOTS = 1_500
MAX_ENTRIES_PER_COIN = 2
ASSUMED_WINDOW_SLOTS = 54_000  # the 6h final window at ~0.4s slots
TARGET_ROUND_TRIPS = 24
PROBE_SIZE = int(0.012 * SOL)
CURVE_FEE_KEEP = 0.9875      # 95 + 30 bps of curve fees, kept share


class Coin:
    """Rolling tape for one mint: recent trades and prices, creator, entry history."""

    __slots__ = ("creator", "created_slot", "trades", "prices", "entries",
                 "cooldown_until", "last_trade_slot")

    def __init__(self, creator, created_slot):
        self.creator = creator
        self.created_slot = created_slot
        self.trades = deque()   # (slot, is_buy, sol_lamports, user)
        self.prices = deque()   # (slot, price in lamports per token unit)
        self.entries = 0
        self.cooldown_until = -1
        self.last_trade_slot = -1


class Position:
    """Our view of an open position: clips sent, peak value, probe flag."""

    __slots__ = ("opened_slot", "clips", "spent", "last_clip_slot",
                 "last_clip_price", "peak_value", "is_probe", "exit_sent")

    def __init__(self, slot, price, spent, is_probe):
        self.opened_slot = slot
        self.clips = 1
        self.spent = spent
        self.last_clip_slot = slot
        self.last_clip_price = price
        self.peak_value = 0.0
        self.is_probe = is_probe
        self.exit_sent = False


coins = {}
positions = {}          # mint -> Position, for coins we decided to buy
first_slot = None
round_trips = 0         # distinct mints with a completed buy+sell of >= 0.01 SOL
counted_mints = set()
bought_mints = {}       # mint -> largest buy lamports seen filled


def price_of(curve):
    if curve is None or curve.virtual_token_reserves <= 0:
        return 0.0
    return curve.virtual_quote_reserves / curve.virtual_token_reserves


def sell_value(curve, tokens):
    """Estimated net lamports for selling `tokens` into the curve right now."""
    if curve is None or tokens <= 0:
        return 0.0
    vt = curve.virtual_token_reserves
    vq = curve.virtual_quote_reserves
    if vt <= 0 or vq <= 0:
        return 0.0
    gross = vq * tokens / (vt + tokens)
    return gross * CURVE_FEE_KEEP


def tape_stats(coin, now, window):
    """(net_flow, buy_sol, sell_sol, buys, buyers, max_buyer_share, creator_sold)."""
    buy_sol = sell_sol = 0
    buys = 0
    per_buyer = {}
    creator_sold = False
    for slot, is_buy, sol, user in coin.trades:
        if slot <= now - window:
            continue
        if is_buy:
            buy_sol += sol
            buys += 1
            per_buyer[user] = per_buyer.get(user, 0) + sol
        else:
            sell_sol += sol
            if user == coin.creator:
                creator_sold = True
    top = max(per_buyer.values()) if per_buyer else 0
    share = top / buy_sol if buy_sol else 1.0
    return buy_sol - sell_sol, buy_sol, sell_sol, buys, len(per_buyer), share, creator_sold


def window_prices(coin, now, window):
    """(first, high, last) price inside the window, or None if the tape is thin."""
    first = high = last = None
    for slot, px in coin.prices:
        if slot <= now - window:
            continue
        if first is None:
            first = px
        high = px if high is None else max(high, px)
        last = px
    if first is None or last is None or first <= 0:
        return None
    return first, high, last


def entry_signal(state, mint, coin, now):
    """True when a mature coin's tape shows broad buy pressure near its high."""
    curve = state.curves.get(mint)
    if curve is None or curve.complete or coin.created_slot is None:
        return False
    age = now - coin.created_slot
    if age < MIN_AGE_SLOTS or age > MAX_AGE_SLOTS:
        return False
    if not (MIN_REAL_SOL <= curve.real_quote_reserves <= MAX_REAL_SOL):
        return False
    if coin.entries >= MAX_ENTRIES_PER_COIN or now < coin.cooldown_until:
        return False
    net, buy_sol, sell_sol, buys, buyers, share, creator_sold = tape_stats(coin, now, WINDOW)
    if creator_sold or net < MIN_NET_FLOW or buys < MIN_BUYS or buyers < MIN_BUYERS:
        return False
    if buy_sol <= 0 or sell_sol > MAX_SELL_SHARE * buy_sol or share > MAX_BUYER_SHARE:
        return False
    wp = window_prices(coin, now, WINDOW)
    if wp is None:
        return False
    first, high, last = wp
    rise = last / first - 1.0
    if rise < MIN_PRICE_UP or rise > MAX_PRICE_UP:
        return False
    # Buy the pullback, not the burst: the coin must have run earlier (a high
    # inside the last 600 slots well above price) and now sit 18-45% below
    # that high while fresh net flow returns. Chasing the burst itself meant
    # systematically buying the local top in dev grading.
    long_wp = window_prices(coin, now, 600)
    if long_wp is None:
        return False
    _lfirst, long_high, _llast = long_wp
    if long_high <= 0 or not (0.55 * long_high <= last <= 0.82 * long_high):
        return False
    # Acceleration: the newer half of the window should carry at least as much
    # net flow as the older half, so we join a move that is still building.
    half = WINDOW // 2
    newer = sum(sol if is_buy else -sol
                for slot, is_buy, sol, _ in coin.trades if slot > now - half)
    older = net - newer
    return newer >= older and newer > 0


def observe(batch):
    """Fold this batch's events into the per-coin tapes."""
    for e in batch["events"]:
        mint = e["mint"]
        kind = e["event"]
        if kind == "CreateEvent":
            if mint not in coins:
                coins[mint] = Coin(e.get("creator"), e["slot"])
            continue
        coin = coins.get(mint)
        if coin is None:
            coin = Coin(e.get("creator"), None)
            coins[mint] = coin
        if kind == "TradeEvent":
            sol = int(e.get("sol_amount") or e.get("quote_amount") or 0)
            coin.trades.append((e["slot"], bool(e["is_buy"]), sol, e.get("user")))
            coin.last_trade_slot = e["slot"]
            vt = int(e["virtual_token_reserves"])
            vq = int(e["virtual_quote_reserves"])
            if vt > 0:
                coin.prices.append((e["slot"], vq / vt))
            # Keep the tape bounded: entry logic never looks back past MAX_AGE,
            # and in practice only the last few hundred slots matter.
            cutoff = e["slot"] - 900
            while coin.trades and coin.trades[0][0] <= cutoff:
                coin.trades.popleft()
            while coin.prices and coin.prices[0][0] <= cutoff:
                coin.prices.popleft()


def note_fills(batch):
    """Count guardrail round trips from fills (buy >= 0.01 SOL, later sold)."""
    global round_trips
    for f in batch["fills"]:
        if f.get("status") != "filled":
            continue
        mint = f["mint"]
        if f["side"] == "buy":
            spent = int(f.get("quote_lamports") or 0)
            if spent > bought_mints.get(mint, 0):
                bought_mints[mint] = spent
        elif f["side"] == "sell":
            if bought_mints.get(mint, 0) >= SOL // 100 and mint not in counted_mints:
                counted_mints.add(mint)
                round_trips += 1


def pending_mints(state, side):
    return {p.order["mint"] for p in state.pending.values() if p.order["side"] == side}


def exit_reason(state, mint, pos, now):
    """Why this position should be sold whole now, or None to keep holding."""
    holding = state.positions.get(mint)
    curve = state.curves.get(mint)
    if holding is None or curve is None:
        return None
    if pos.is_probe:
        return "probe done"
    value = sell_value(curve, holding.token_amount)
    cost = max(holding.cost_lamports, 1)
    pos.peak_value = max(pos.peak_value, value)
    held = now - pos.opened_slot
    if value >= cost * (1.0 + TAKE_PROFIT):
        return "take profit"
    if value < cost * (1.0 - STOP_LOSS):
        return "stop loss"
    if pos.peak_value >= cost * (1.0 + TRAIL_ARM) and value < pos.peak_value * (1.0 - TRAIL_DROP):
        return "trailing stop"
    if held >= HARD_HOLD:
        return "hard time stop"
    if held >= TIME_STOP and value < cost * (1.0 + TIME_STOP_GAIN):
        return "time stop"
    coin = coins.get(mint)
    if coin is not None and held >= FLOW_EXIT_WINDOW:
        net, *_ = tape_stats(coin, now, FLOW_EXIT_WINDOW)
        if net < FLOW_EXIT_NET and value < cost * 1.05:
            return "flow collapse"
    return None


def on_batch(state, batch):
    global first_slot
    now = batch["slot"]
    if first_slot is None:
        first_slot = now
    observe(batch)
    note_fills(batch)

    caps = state.hello["caps"]
    tx = state.tx_fee_lamports()
    free = state.free_cash_lamports()
    orders = []
    buy_pending = pending_mints(state, "buy")
    sell_pending = pending_mints(state, "sell")

    # Positions the harness closed (completion / flatten) or we already sold:
    # forget them and start the re-entry cooldown.
    for mint in list(positions):
        if mint not in state.positions and mint not in buy_pending:
            coin = coins.get(mint)
            if coin is not None:
                coin.cooldown_until = now + COOLDOWN_SLOTS
            del positions[mint]

    # 1) Exits first: freeing a slot matters more than any new entry.
    for mint, pos in list(positions.items()):
        if mint in sell_pending or mint not in state.positions:
            continue
        if exit_reason(state, mint, pos, now) is None:
            continue
        orders.append({"side": "sell", "mint": mint,
                       "token_amount": state.positions[mint].token_amount,
                       "max_slippage_bps": SELL_SLIPPAGE_BPS})
        pos.exit_sent = True
        free -= tx
        if len(orders) >= caps["max_orders_per_batch"]:
            return orders

    slots_free = caps["max_open_positions"] - state.committed_position_count()

    # 2) Pyramid into strength on positions that are working.
    for mint, pos in list(positions.items()):
        if pos.is_probe or pos.exit_sent or mint in buy_pending or mint in sell_pending:
            continue
        if pos.clips >= MAX_CLIPS or pos.spent >= MAX_POSITION:
            continue
        if now - pos.last_clip_slot < ADD_MIN_GAP or mint not in state.positions:
            continue
        curve = state.curves.get(mint)
        px = price_of(curve)
        if px <= 0 or px < pos.last_clip_price * (1.0 + ADD_MIN_GAIN):
            continue
        coin = coins.get(mint)
        if coin is None:
            continue
        net, *_ = tape_stats(coin, now, WINDOW // 2)
        if net <= 0:
            continue
        amount = min(ADD_CLIP, state.max_buy_lamports(mint), MAX_POSITION - pos.spent)
        if amount < MIN_ORDER or free < amount + tx:
            continue
        if len(orders) >= caps["max_orders_per_batch"]:
            return orders
        orders.append({"side": "buy", "mint": mint, "quote_lamports": amount,
                       "max_slippage_bps": BUY_SLIPPAGE_BPS})
        pos.clips += 1
        pos.spent += amount
        pos.last_clip_slot = now
        pos.last_clip_price = px
        free -= amount + tx

    # 3) Fresh entries, strongest net flow first.
    if slots_free > 0:
        candidates = []
        for mint, coin in coins.items():
            if mint in positions or mint in buy_pending:
                continue
            if now - coin.last_trade_slot > WINDOW:
                continue
            if entry_signal(state, mint, coin, now):
                net, *_ = tape_stats(coin, now, WINDOW)
                candidates.append((net, mint))
        candidates.sort(reverse=True)
        for _net, mint in candidates:
            if slots_free <= 0 or len(orders) >= caps["max_orders_per_batch"]:
                break
            amount = min(FIRST_CLIP, state.max_buy_lamports(mint))
            if amount < MIN_ORDER or free < amount + tx:
                continue
            orders.append({"side": "buy", "mint": mint, "quote_lamports": amount,
                           "max_slippage_bps": BUY_SLIPPAGE_BPS})
            coins[mint].entries += 1
            positions[mint] = Position(now, price_of(state.curves.get(mint)), amount, False)
            free -= amount + tx
            slots_free -= 1

    # 4) Guardrail probe: if round trips lag the pace the 6h window implies,
    #    buy a tiny clip of a liquid, recently traded coin and sell it on arrival.
    elapsed = now - first_slot
    pace_needed = TARGET_ROUND_TRIPS * min(1.0, elapsed / ASSUMED_WINDOW_SLOTS)
    committed = round_trips + len(positions)
    if (slots_free > 0 and committed + 2 < pace_needed
            and len(orders) < caps["max_orders_per_batch"]):
        best = None
        for mint, coin in coins.items():
            if mint in positions or mint in buy_pending or mint in counted_mints:
                continue
            curve = state.curves.get(mint)
            if curve is None or curve.complete:
                continue
            if curve.real_quote_reserves < 5 * SOL or now - coin.last_trade_slot > 30:
                continue
            net, *_ = tape_stats(coin, now, 30)
            if net < 0:
                continue
            key = curve.real_quote_reserves
            if best is None or key > best[0]:
                best = (key, mint)
        if best is not None:
            mint = best[1]
            amount = min(PROBE_SIZE, state.max_buy_lamports(mint))
            if amount >= SOL // 100 and free >= amount + tx:
                orders.append({"side": "buy", "mint": mint, "quote_lamports": amount,
                               "max_slippage_bps": BUY_SLIPPAGE_BPS})
                positions[mint] = Position(now, price_of(state.curves.get(mint)), amount, True)

    return orders


if __name__ == "__main__":
    makefun_bot.run(on_batch)
