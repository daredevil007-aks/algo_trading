import numpy as np, pandas as pd
from core.config import BOOKS, DP, MAX_COST_R, RESET, ROOT, SLIP

ACTIVE = ("PENDING", "SENT", "OPEN")

def cost(px, out, q, slip=SLIP):
    b, s = px * q, out * q
    brk = sum(min(20, max(5, .001 * v)) for v in (b, s))
    exch = 3.4e-5 * (b + s)                                    # exchange + SEBI fees
    return brk + exch + .18 * (brk + exch) + .001 * (b + s) + .00015 * b + DP + slip * (b + s)

def size(book, px, stop, gap, adv):
    cap, risk, mx = book
    v = [cap * risk / max(px - stop, px * gap), cap / mx / px, .01 * adv / px]
    return int(min(v)) if np.isfinite(v).all() else 0

def net_r(px, stop, out, q, slip=SLIP):
    return float(((out - px) * q - cost(px, out, q, slip)) / ((px - stop) * q))

def paused(book, trades, day):
    c = sorted((t for t in trades if t["book"] == book and t["status"] == "CLOSED"
                and t["closed_on"] >= RESET), key=lambda t: t["closed_on"])
    if not c:
        return False
    cap, eq = BOOKS[book][0], np.cumsum([t["pnl"] for t in c])
    week = str(pd.Timestamp(day) - pd.Timedelta(days=7))[:10]
    lost = sum(t["pnl"] for t in c if t["closed_on"] > week)
    return bool(max(0, eq.max()) - eq[-1] > .10 * cap or lost < -.03 * cap)

def admit(book, trades, sym, sector, x, stop, day):
    """Quantity allowed for this book, or 0."""
    mine = [t for t in trades if t["book"] == book and t["status"] in ACTIVE]
    if (len(mine) >= BOOKS[book][2] or any(t["symbol"] == sym for t in mine)
            or sum(t["sector"] == sector for t in mine) >= 2 or paused(book, trades, day)):
        return 0
    q = size(BOOKS[book], x.close, stop, x.gap, x.adv)
    return q if q and cost(x.close, x.close, q) <= MAX_COST_R * (x.close - stop) * q else 0

def blocked(day):
    """events.csv -> (blocked symbols, is the file up to date?)"""
    e, d = pd.read_csv(ROOT / "events.csv"), pd.Timestamp(day)
    e["date"] = pd.to_datetime(e.date)
    span = np.where(e.symbol == "ALL", 2, 7)
    ahead = (e.date - d).dt.days
    hit = e.date.isna() | ((ahead >= 0) & (ahead <= span))
    return set(e.symbol[hit]), bool(e.date.max() >= d + pd.Timedelta(days=7))

def paper_ready(trades):
    r = [t["r"] for t in trades if t["book"] == "paper" and t["status"] == "CLOSED" and t["validated"]]
    return len(r) >= 40 and float(np.mean(r)) > 0
