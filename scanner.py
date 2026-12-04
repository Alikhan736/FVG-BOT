#!/usr/bin/env python3
"""
FVG re-sweep alert scanner  ->  Discord and/or Telegram

Your rules, as code:
  1. Find FVGs on 1D, 4H, 1H, 45m, 15m.
       Bullish: low of candle 3 > high of candle 1   (zone = high1 .. low3)
       Bearish: high of candle 3 < low of candle 1   (zone = high3 .. low1)
  2. Tap candle = the FIRST candle after the FVG that enters the zone. No alert here.
  3. Re-sweep = a LATER candle (up to 100 candles after the tap) trades past the
     tap candle's wick. Wick only, no candle close needed.
       Bullish FVG: price goes BELOW tap candle low   -> BUY
       Bearish FVG: price goes ABOVE tap candle high  -> SELL
  4. Tap candle must be at most 3 days old.
  5. One alert per setup, then it is remembered in state.json.

Usage:
  python scanner.py            normal run (sends alerts)
  python scanner.py --list     print every triggered / watching setup, send nothing
  python scanner.py --test     send one test message
"""
import argparse
import json
import os
import sys
import time
from zoneinfo import ZoneInfo  # noqa: F401  (pandas uses it for tz names)

import numpy as np
import pandas as pd
import requests

# ============================ SETTINGS ============================

# your name : (Yahoo ticker, number of decimals to show)
SYMBOLS = {
    "XAUUSD": ("XAUUSD=X", 2),   # spot gold
    "US100":  ("NQ=F", 1),       # Nasdaq futures
    "US500":  ("ES=F", 2),       # S&P 500 futures
    "US30":   ("YM=F", 0),       # Dow futures
    "EURUSD": ("EURUSD=X", 5),
}

# timeframe name : minutes
TIMEFRAMES = {"1D": 1440, "4H": 240, "1H": 60, "45m": 45, "15m": 15}

MAX_TAP_AGE = pd.Timedelta(days=3)   # rule 4
MAX_SWEEP_CANDLES = 100              # rule 3

# 4H, 45m and 1D candles are built by this script from 1H and 15m data.
# Most brokers start the trading day at 17:00 New York time. If your broker's
# candles do not line up with the bot's, change this hour.
ANCHOR_NY_HOUR = 17

# OFF by default (you did not ask for it).
# If True: a setup is ignored when a candle CLOSES fully through the far side
# of the FVG zone between the tap and the sweep.
INVALIDATE_IF_CLOSED_THROUGH = False

DISPLAY_TZ = os.environ.get("DISPLAY_TZ", "Asia/Karachi")
STATE_FILE = os.environ.get("STATE_FILE", "state.json")
KEEP_STATE_DAYS = 14
MAX_ALERTS_PER_RUN = 15

# ================================================================


# ---------------------------- data ----------------------------

def download(ticker, interval, periods):
    """Get candles from Yahoo. Returns a table with Open High Low Close, index in UTC."""
    import yfinance as yf
    last_err = None
    for period in periods:
        for attempt in range(2):
            try:
                df = yf.Ticker(ticker).history(period=period, interval=interval,
                                               auto_adjust=False)
                if df is not None and len(df) > 20:
                    df = df[["Open", "High", "Low", "Close"]].dropna()
                    idx = pd.to_datetime(df.index)
                    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
                    df.index = idx
                    df = df[~df.index.duplicated(keep="last")].sort_index()
                    return df
            except Exception as e:  # noqa: BLE001
                last_err = e
            time.sleep(2)
    raise RuntimeError(f"no data for {ticker} {interval}: {last_err}")


def rebuild(df, minutes):
    """Make bigger candles (45m, 4H, 1D) from smaller ones, starting at ANCHOR_NY_HOUR New York time."""
    ny = df.index.tz_convert("America/New_York").tz_localize(None)
    shift = pd.Timedelta(hours=ANCHOR_NY_HOUR)
    start = (ny - shift).floor(f"{minutes}min") + shift
    out = df.groupby(start.values).agg(Open=("Open", "first"), High=("High", "max"),
                                       Low=("Low", "min"), Close=("Close", "last"))
    idx = pd.DatetimeIndex(out.index).tz_localize(
        "America/New_York", ambiguous="NaT", nonexistent="shift_forward")
    out.index = idx.tz_convert("UTC")
    out = out[out.index.notna()]
    return out.iloc[1:]  # first bucket is usually half-filled, drop it


# ---------------------------- the strategy ----------------------------

def scan_frame(df, tf, minutes, symbol, now):
    """Return a list of setups (status 'triggered' or 'watching') for one timeframe."""
    n = len(df)
    if n < 6:
        return []
    t = df.index
    h = df["High"].to_numpy(float)
    l = df["Low"].to_numpy(float)
    c = df["Close"].to_numpy(float)
    complete = np.asarray((t + pd.Timedelta(minutes=minutes)) <= now)
    found = []

    for direction in ("bull", "bear"):
        if direction == "bull":
            cand = np.nonzero(l[2:] > h[:-2])[0] + 2
        else:
            cand = np.nonzero(h[2:] < l[:-2])[0] + 2

        for i in cand:                     # i = candle 3 of the FVG
            if not complete[i]:            # candle 3 still forming: FVG not final yet
                continue
            if direction == "bull":
                zlo, zhi = h[i - 2], l[i]
                touch = l[i + 1:] <= zhi
            else:
                zlo, zhi = h[i], l[i - 2]
                touch = h[i + 1:] >= zlo
            if not touch.any():
                continue                   # never tapped yet
            j = i + 1 + int(touch.argmax())  # tap candle = first touch
            if now - t[j] > MAX_TAP_AGE:
                continue                   # rule 4: tap too old

            stop = min(n, j + 1 + MAX_SWEEP_CANDLES)
            if direction == "bull":
                level = l[j]
                swept = l[j + 1:stop] < level
            else:
                level = h[j]
                swept = h[j + 1:stop] > level

            if swept.any():
                k = j + 1 + int(swept.argmax())
                if INVALIDATE_IF_CLOSED_THROUGH:
                    closes = c[j:k]
                    if direction == "bull" and (closes < zlo).any():
                        continue
                    if direction == "bear" and (closes > zhi).any():
                        continue
                status, sweep_time = "triggered", t[k]
            else:
                if (n - 1 - j) >= MAX_SWEEP_CANDLES:
                    continue               # waited more than 100 candles, setup is dead
                status, sweep_time = "watching", None

            found.append({
                "id": f"{symbol}|{tf}|{direction}|{t[i].isoformat()}",
                "symbol": symbol, "tf": tf,
                "side": "BUY" if direction == "bull" else "SELL",
                "kind": "bullish" if direction == "bull" else "bearish",
                "zone_lo": float(zlo), "zone_hi": float(zhi),
                "tap_time": t[j], "level": float(level),
                "level_name": "tap candle low" if direction == "bull" else "tap candle high",
                "sweep_time": sweep_time, "status": status,
            })
    return found


# ---------------------------- messages ----------------------------

def fmt_price(x, dec):
    return f"{x:,.{dec}f}"


def fmt_time(ts):
    return ts.tz_convert(DISPLAY_TZ).strftime("%a %d %b %H:%M %Z")


def make_message(s, price, dec):
    return (
        f"{s['side']}  {s['symbol']}\n"
        f"FVG timeframe: {s['tf']} ({s['kind']})\n"
        f"FVG zone: {fmt_price(s['zone_lo'], dec)} - {fmt_price(s['zone_hi'], dec)}\n"
        f"Tap candle: {fmt_time(s['tap_time'])}\n"
        f"Swept level: {fmt_price(s['level'], dec)} ({s['level_name']})\n"
        f"Swept at: {fmt_time(s['sweep_time'])}\n"
        f"Current price: {fmt_price(price, dec)}\n"
        f"(prices are from the data feed, your broker may differ a little)"
    )


def _send_telegram(text):
    token = os.environ.get("TELEGRAM_TOKEN")
    chat = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        return None                      # not set up
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          data={"chat_id": chat, "text": text}, timeout=20)
        if not r.ok:
            print("Telegram error:", r.status_code, r.text[:200])
        return r.ok
    except requests.RequestException as e:
        print("Telegram error:", e)
        return False


def _send_discord(text):
    url = os.environ.get("DISCORD_WEBHOOK_URL")
    if not url:
        return None                      # not set up
    lines = text.split("\n")
    lines[0] = f"**{lines[0]}**"         # first line bold in Discord
    try:
        r = requests.post(url, json={"content": "\n".join(lines)[:1900]}, timeout=20)
        if not r.ok:
            print("Discord error:", r.status_code, r.text[:200])
        return r.ok
    except requests.RequestException as e:
        print("Discord error:", e)
        return False


def notify(text):
    """Send to every channel that is set up (Discord and/or Telegram).
    True if at least one channel got it. If none is set up, print it."""
    results = [_send_discord(text), _send_telegram(text)]
    if all(r is None for r in results):
        print("[no Discord/Telegram keys set, printing instead]\n" + text + "\n")
        return False
    return any(r is True for r in results)


# ---------------------------- state ----------------------------

def load_state():
    try:
        with open(STATE_FILE) as f:
            st = json.load(f)
        st.setdefault("seeded", [])
        st.setdefault("seen", {})
        st.setdefault("warned", {})
        return st
    except (FileNotFoundError, json.JSONDecodeError):
        return {"seeded": [], "seen": {}, "warned": {}}


def save_state(state, before):
    if json.dumps(state, sort_keys=True) == json.dumps(before, sort_keys=True):
        return  # nothing changed, do not touch the file
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=1, sort_keys=True)


# ---------------------------- main ----------------------------

def get_setups(now):
    """Download data and scan everything.
    Returns ({symbol: (setups, price, decimals)}, {symbol: error text})."""
    result, errors = {}, {}
    for name, (ticker, dec) in SYMBOLS.items():
        try:
            d15 = download(ticker, "15m", ["59d", "1mo"])
            d1h = download(ticker, "1h", ["729d", "2y", "max"])
        except Exception as e:  # noqa: BLE001
            print(f"[skip] {name}: {e}")
            errors[name] = str(e)[:150]
            continue
        frames = {"15m": d15, "1H": d1h,
                  "45m": rebuild(d15, 45), "4H": rebuild(d1h, 240), "1D": rebuild(d1h, 1440)}
        setups = []
        for tf, minutes in TIMEFRAMES.items():
            setups += scan_frame(frames[tf], tf, minutes, name, now)
        price = float(d15["Close"].iloc[-1])
        print(f"{name}: last candle {d15.index[-1]}  price {price}  setups {len(setups)}")
        result[name] = (setups, price, dec)
    return result, errors


def cmd_list():
    now = pd.Timestamp.now(tz="UTC")
    result, errors = get_setups(now)
    for name, err in errors.items():
        print(f"\n===== {name}: NO DATA ({err}) =====")
    for name, (setups, price, dec) in result.items():
        print(f"\n===== {name}  (price {fmt_price(price, dec)}) =====")
        if not setups:
            print("  nothing")
        for s in sorted(setups, key=lambda x: (x["status"], x["tf"])):
            zone = f"{fmt_price(s['zone_lo'], dec)}-{fmt_price(s['zone_hi'], dec)}"
            if s["status"] == "triggered":
                extra = f"swept {fmt_price(s['level'], dec)} at {fmt_time(s['sweep_time'])}"
            else:
                extra = f"waiting for price to pass {fmt_price(s['level'], dec)}"
            print(f"  {s['status']:<9} {s['side']:<4} {s['tf']:<3} {s['kind']} zone {zone} "
                  f"tap {fmt_time(s['tap_time'])} | {extra}")


def cmd_run():
    now = pd.Timestamp.now(tz="UTC")
    state = load_state()
    before = json.loads(json.dumps(state))
    seen = state["seen"]
    now_iso = now.isoformat()

    result, errors = get_setups(now)

    # Tell you (at most once every 12 hours per market) when a market has no data
    warned = state["warned"]
    for name, err in errors.items():
        last = warned.get(name)
        if last is None or pd.Timestamp(last) < now - pd.Timedelta(hours=12):
            if notify(f"Data problem: no prices for {name}.\n{err}\n"
                      f"The bot skips {name} until this is fixed. Next reminder in 12 hours."):
                warned[name] = now_iso
    for name in result:
        warned.pop(name, None)           # data is back, forget the warning

    to_alert, seeded_msgs = [], []
    for name, (setups, price, dec) in result.items():
        triggered = [s for s in setups if s["status"] == "triggered" and s["id"] not in seen]
        if name not in state["seeded"]:
            # First time we see this symbol: remember old stuff silently (you said no old alerts)
            for s in triggered:
                seen[s["id"]] = now_iso
            state["seeded"].append(name)
            seeded_msgs.append(f"{name}: ignored {len(triggered)} old setup(s)")
        else:
            to_alert += [(s, price, dec) for s in triggered]

    if seeded_msgs:
        notify("FVG alert bot is live.\n" + "\n".join(seeded_msgs))

    to_alert.sort(key=lambda x: x[0]["sweep_time"])
    try:
        for s, price, dec in to_alert[:MAX_ALERTS_PER_RUN]:
            if notify(make_message(s, price, dec)):
                seen[s["id"]] = now_iso   # only remember it if the message really went out
        extra = to_alert[MAX_ALERTS_PER_RUN:]
        if extra:
            lines = [f"{s['side']} {s['symbol']} {s['tf']} swept {fmt_price(s['level'], d)}"
                     for s, _, d in extra]
            if notify(f"{len(extra)} more setups triggered:\n" + "\n".join(lines)):
                for s, _, _ in extra:
                    seen[s["id"]] = now_iso
    finally:
        # forget very old entries, then save (even if something crashed above)
        cutoff = now - pd.Timedelta(days=KEEP_STATE_DAYS)
        for k in [k for k, v in seen.items() if pd.Timestamp(v) < cutoff]:
            del seen[k]
        save_state(state, before)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="print all setups, send nothing")
    ap.add_argument("--test", action="store_true", help="send a test Telegram message")
    a = ap.parse_args()
    if a.test:
        ok = notify("Test message from your FVG alert bot. If you see this, alerts work.")
        sys.exit(0 if ok else 1)
    if a.list:
        cmd_list()
    else:
        cmd_run()


if __name__ == "__main__":
    main()
