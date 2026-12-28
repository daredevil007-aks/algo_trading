import argparse, json
import numpy as np, pandas as pd
from core import risk, store
from core.config import BOOKS, E, MAX_AGENT_CALLS, ROOT
from core.data import clean, history, load
from core.strategy import PATTERNS, entries, exits, panel, regime, simulate

def last_day():
    return f"{history('Nifty 50', days=15).index[-1]:%Y-%m-%d}"

def close(t, out, day):
    r = risk.net_r(t["px"], t["stop"], out, t["qty"], 0 if t["book"] == "real" else risk.SLIP)
    store.save(t, status="CLOSED", out=float(out), closed_on=day, r=r, pnl=r * (t["px"] - t["stop"]) * t["qty"])

def update_open(trades, F, day):
    lines = []
    for t in trades:
        if t["status"] not in risk.ACTIVE or t["day"] == day:
            continue
        real, f = t["book"] == "real", F.get(t["symbol"])
        if real and t["status"] == "PENDING":
            store.save(t, status="EXPIRED")
        elif real and t["status"] == "SENT":
            lines.append(f"CHECK BROKER APP: {t['id']} was sent but not confirmed. Then log it.")
        elif f is None:
            lines.append(f"NO CLEAN DATA: {t['symbol']} ({t['book']}). Check it by hand.")
        else:
            px, stop, out, j, st = simulate(f, exits(f), t["pattern"], f.index.get_loc(pd.Timestamp(t["day"])))
            if real and st != "OPEN":
                store.save(t, exit_due=True)
                lines.append(f"EXIT DUE: sell {t['qty']} {t['symbol']} at the open and cancel its GTT.\n  id: {t['id']}")
            elif not real:
                t.update(px=float(px), stop=float(stop))
                close(t, out, f"{f.index[j]:%Y-%m-%d}") if st == "CLOSED" else store.save(t, status="OPEN")
    return lines

def _scan(day, nifty, vix):
    uni = pd.read_csv(ROOT / "nifty200.csv").set_index("Symbol")
    ev = json.loads((ROOT / "evidence.json").read_text())
    raw = {s: d for s in uni.index if (d := load(s)) is not None and len(d) and f"{d.index[-1]:%Y-%m-%d}" == day}
    if len(raw) < .98 * len(uni):
        raise RuntimeError("less than 98% of stocks updated")
    F = panel({s: d for s, d in raw.items() if clean(d)})
    trades, reg = store.trades(), regime(nifty, vix).iloc[-1]
    lines = update_open(trades, F, day)
    stop_list, fresh = risk.blocked(day)
    if not fresh:
        lines.append("events.csv is out of date: live orders are off tonight.")
    if "ALL" in stop_list:
        return lines + ["Market-wide event ahead: no new trades."]
    cands = []
    for s, f in F.items():
        hit = entries(f).iloc[-1]
        cands += [(ev[p]["ok"], ev[p]["mean"], s, p) for p in PATTERNS
                  if hit[p] and s not in stop_list and ev[p]["regime"].get(reg, 1) > 0]
    from core.agents import GRAPH
    calls = 0
    for ok, mean, s, p in sorted(cands, reverse=True):
        if calls == MAX_AGENT_CALLS:
            break
        x, sector = F[s].iloc[-1], uni.Industry[s]
        stop = x.close - 2 * x.atr
        qty = {b: q for b in BOOKS if (q := risk.admit(b, trades, s, sector, x, stop, day))}
        if not qty:
            continue
        calls += 1
        facts = {"pattern": p, "regime": reg, "close": round(x.close, 2), "stop": round(stop, 2),
                 "past_trades": ev[p]["n"], "win_rate": ev[p].get("win"), "expectancy_R": mean, "lower_bound_R": ev[p]["lo"]}
        a = GRAPH.invoke({"company": uni["Company Name"][s], "facts": facts})
        if a["veto"]:
            qty = {"vetoed": max(qty.values())}
        for b, q in qty.items():
            t = {"id": f"{day}_{s}_{p}_{b}", "book": b, "symbol": s, "pattern": p, "sector": sector, "day": day,
                 "status": "PENDING", "qty": q, "atr": float(x.atr), "limit": float(x.close + .5 * x.atr),
                 "stop": float(stop), "validated": ok, "veto": a["veto"],
                 "live_ok": bool(ok and ev[p]["small_ok"] and a["checked"] and fresh)}
            store.save(t)
            trades.append(t)
        tag = "VALIDATED" if ok else "PAPER ONLY, not validated"
        if a["veto"]:
            lines.append(f"VETOED {s} {p}: {a['veto']}")
        else:
            lines.append(f"{s} | {p} | {tag}{'' if a['checked'] else ' | NEWS UNCHECKED'}\n  buy up to {x.close + .5 * x.atr:.2f}, "
                         f"stop {stop:.2f}, qty {qty}\n  why: {a['why']}\n  risks: {a['risks']}\n  id: {day}_{s}_{p}_real")
    return lines

def scan():
    nifty, vix = history("Nifty 50"), history("India VIX")
    day = f"{nifty.index[-1]:%Y-%m-%d}"
    ref = store.lock(day)
    if not ref:
        return print(day, "already handled")
    try:
        lines = _scan(day, nifty, vix)
        ref.update({"status": "DONE"})
    except Exception as e:
        ref.delete()                     # lets the backup runner try again
        store.alert(f"RUN FAILED {day}: no new trades", type(e).__name__)
        raise
    store.alert(f"Scan {day}", "\n\n".join(lines) or "No trade today.")

def trade(live):
    day, trades = last_day(), store.trades()
    todo = [t for t in trades if t["book"] == "real" and (
        (t["status"] == "PENDING" and t["day"] == day) or (t["status"] == "OPEN" and t.get("exit_due")))]
    for t in sorted(todo, key=lambda t: t["status"]):
        print("SELL" if t["status"] == "OPEN" else "BUY", t["symbol"], t["qty"], "limit", round(t["limit"], 2),
              "stop", round(t["stop"], 2), "live_ok", t["live_ok"], "|", t["id"])
    if not todo or not live:
        return print("Nothing was sent. Place these yourself, then use `log`.")
    if E.get("LIVE_TRADING") != "yes" or input("Real money. Type LIVE to send these orders: ") != "LIVE":
        return print("Cancelled.")
    from core import broker
    ready = risk.paper_ready(trades)
    for t in sorted(todo, key=lambda t: t["status"]):          # exits first
        entry = t["status"] == "PENDING"
        if entry and not (ready and t["live_ok"]):
            print("Not allowed live yet:", t["symbol"])
            continue
        store.save(t, status="SENT")     # recorded first, so a crash can never send it twice
        try:
            res = broker.buy(t) if entry else broker.sell(t)
        except Exception as e:
            store.alert(f"CHECK BROKER APP NOW: {t['symbol']}", f"{type(e).__name__}. Confirm the position and its stop, then log it.")
            continue
        if res["status"] == "CLOSED":
            close(t, res["out"], f"{pd.Timestamp.now('Asia/Kolkata'):%Y-%m-%d}")
        else:
            store.save(t, **res)
        store.alert(f"{t['symbol']}: {res['note']}")

def log(tid, status, price, qty):
    t = next(t for t in store.trades() if t["id"] == tid)
    if status == "OPEN":
        store.save(t, status="OPEN", px=price, qty=qty or t["qty"], stop=price - 2 * t["atr"])
        print(f"Set a GTT sell now. Trigger: {t['stop']:.2f}")
    elif status == "CLOSED":
        close(t, price, f"{pd.Timestamp.now('Asia/Kolkata'):%Y-%m-%d}")
    else:
        store.save(t, status="SKIPPED")

def report():
    done, out = [t for t in store.trades() if t["status"] == "CLOSED"], []
    for b in [*BOOKS, "vetoed"]:
        r = [t["r"] for t in done if t["book"] == b]
        if r:
            pnl = sum(t["pnl"] for t in done if t["book"] == b)
            out.append(f"{b}: {len(r)} trades, win {np.mean(np.array(r) > 0):.0%}, avg {np.mean(r):+.2f}R, pnl Rs {pnl:,.0f}")
    store.alert("Weekly report", "\n".join(out) or "No closed trades yet.")

def check():
    day = last_day()
    if (store.run_ref(day).get().to_dict() or {}).get("status") != "DONE":
        store.alert(f"MISSED RUN {day}: treat today as no-trade")

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["scan", "trade", "log", "report", "check"])
    a.add_argument("args", nargs="*", help="log: ID OPEN|CLOSED|SKIPPED [price] [qty]")
    a.add_argument("--live", action="store_true")
    a = a.parse_args()
    if a.cmd == "trade":
        trade(a.live)
    elif a.cmd == "log":
        tid, status, *n = a.args
        if status not in ("OPEN", "CLOSED", "SKIPPED") or (status != "SKIPPED" and not n):
            raise SystemExit("usage: log ID OPEN|CLOSED|SKIPPED [price] [qty]")
        log(tid, status, float(n[0]) if n else None, int(n[1]) if len(n) > 1 else None)
    else:
        {"scan": scan, "report": report, "check": check}[a.cmd]()
