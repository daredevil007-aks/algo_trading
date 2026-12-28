import functools, json, time, urllib.request
import pandas as pd, pyotp
from SmartApi import SmartConnect
from core.config import E, ROOT

MASTER = "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json"
INDEX = ("Nifty 50", "India VIX")

@functools.cache
def api():
    s = SmartConnect(api_key=E["ANGEL_API_KEY"])
    r = s.generateSession(E["ANGEL_CLIENT_ID"], E["ANGEL_PIN"], pyotp.TOTP(E["ANGEL_TOTP_SEED"]).now())
    if not r.get("status"):
        raise RuntimeError("Angel One login failed")
    return s

@functools.cache
def master():
    rows = json.load(urllib.request.urlopen(MASTER, timeout=60))
    return {r["symbol"].removesuffix("-EQ"): r for r in rows
            if r["exch_seg"] == "NSE" and (r["symbol"].endswith("-EQ") or r["symbol"] in INDEX)}

def _fetch(sym, a, b):
    q = {"exchange": "NSE", "symboltoken": master()[sym]["token"], "interval": "ONE_DAY",
         "fromdate": f"{a:%Y-%m-%d} 00:00", "todate": f"{b:%Y-%m-%d} 23:59"}
    for i in range(6):
        time.sleep(.4 * 2 ** i)          # stays under 3/sec and 180/min, then backs off
        try:
            r = api().getCandleData(q)
            if r.get("status"):
                return r.get("data") or []
        except Exception:
            pass
    raise RuntimeError(f"no candles for {sym}")

def history(sym, days=640, cache=False):
    path = ROOT / "data" / f"{sym}.parquet"
    if cache and path.exists():
        return pd.read_parquet(path)
    now = pd.Timestamp.now("Asia/Kolkata").tz_localize(None)
    end, rows = now.normalize(), []
    a = end - pd.Timedelta(days=days)
    while a <= end:                      # 650 calendar days is under 500 candles per call
        b = min(a + pd.Timedelta(days=650), end)
        rows += _fetch(sym, a, b)
        a = b + pd.Timedelta(days=1)
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
    df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("date")).dt.tz_localize(None)).normalize()
    df = df[~df.index.duplicated()].sort_index().astype(float)
    if now.hour < 16:
        df = df[df.index < end]          # never use today's unfinished candle
    if cache:
        path.parent.mkdir(exist_ok=True)
        df.to_parquet(path)
    return df

def load(sym, **kw):
    try:
        return history(sym, **kw)
    except Exception:
        return None

def clean(d):
    """False = quarantine: broken candles, or a 20%+ gap that may be an unadjusted split."""
    d = d.tail(250)
    ok = (d.low <= d[["open", "close"]].min(axis=1)) & (d.high >= d[["open", "close"]].max(axis=1))
    return bool(ok.all() and d.volume.iloc[-1] > 0 and (d.open / d.close.shift() - 1).abs().max() < .2)
