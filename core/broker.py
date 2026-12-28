import time
from core.data import api, master

def _tick(sym, px):
    t = float(master()[sym]["tick_size"]) / 100      # the master file stores paise
    return round(round(px / t) * t, 2)

def _base(sym, side):
    return {"tradingsymbol": f"{sym}-EQ", "symboltoken": master()[sym]["token"], "exchange": "NSE",
            "transactiontype": side, "producttype": "DELIVERY"}

def _ltp(sym):
    return float(api().ltpData("NSE", f"{sym}-EQ", master()[sym]["token"])["data"]["ltp"])

def _status(oid):
    return next(o for o in api().orderBook()["data"] or [] if o["orderid"] == oid)

def _order(sym, side, qty, price):
    """Limit order. Waits up to a minute, cancels the rest, returns (filled quantity, average price)."""
    oid = api().placeOrder({**_base(sym, side), "variety": "NORMAL", "ordertype": "LIMIT", "duration": "DAY",
                            "price": _tick(sym, price), "quantity": qty, "squareoff": "0", "stoploss": "0"})
    if not oid:
        raise RuntimeError("order not accepted")
    for _ in range(12):
        time.sleep(5)
        if _status(oid)["status"] in ("complete", "rejected", "cancelled"):
            break
    else:
        api().cancelOrder(oid, "NORMAL")
        time.sleep(3)
    o = _status(oid)
    return int(o["filledshares"]), float(o["averageprice"])

def buy(t):
    if _ltp(t["symbol"]) > t["limit"]:
        return {"status": "SKIPPED", "note": "price ran past the limit"}
    q, px = _order(t["symbol"], "BUY", t["qty"], t["limit"])
    if not q:
        return {"status": "SKIPPED", "note": "not filled"}
    stop, gtt = px - 2 * t["atr"], None
    try:
        gtt = api().gttCreateRule({**_base(t["symbol"], "SELL"), "qty": q, "disclosedqty": q, "timeperiod": 365,
                                   "triggerprice": _tick(t["symbol"], stop), "price": _tick(t["symbol"], stop * .99)})
    except Exception:
        pass
    note = "bought, GTT stop set" if gtt else "URGENT: bought but NO STOP. Set the GTT in the app now."
    return {"status": "OPEN", "qty": q, "px": px, "stop": stop, "gtt": gtt, "note": note}

def sell(t):
    if t.get("gtt"):
        r = api().gttCancelRule({"id": t["gtt"], "symboltoken": master()[t["symbol"]]["token"], "exchange": "NSE"})
        if not r.get("status"):          # it may have triggered already, so never sell twice
            raise RuntimeError("GTT not cancelled")
    q, px = _order(t["symbol"], "SELL", t["qty"], _ltp(t["symbol"]) * .995)
    if q < t["qty"]:
        raise RuntimeError(f"only {q} sold")
    return {"status": "CLOSED", "out": px, "note": "sold"}
