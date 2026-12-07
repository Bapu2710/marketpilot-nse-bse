from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
import requests
from dotenv import load_dotenv

APP_DIR = Path(__file__).resolve().parent
WATCHLIST_FILE = APP_DIR / "watchlists.json"
load_dotenv(APP_DIR / ".env")

st.set_page_config(
    page_title="MarketPilot | NSE + BSE Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ------------------------- UI THEME -------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --mp-bg:#f5f7fb; --mp-panel:#ffffff; --mp-line:#e2e8f0; --mp-muted:#64748b; --mp-text:#172033; --mp-accent:#0f9d75; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:#f5f7fb; color:#172033; }
[data-testid="stHeader"] { background:rgba(245,247,251,.92); }
[data-testid="stSidebar"] { background:#fff; border-right:1px solid #e2e8f0; }
[data-testid="stSidebar"] * { color:#172033; }
.block-container { padding:1.35rem 1rem 2.25rem; max-width:1600px; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; color:#172033; letter-spacing:-.025em; }
.hero { padding:1.35rem 1.55rem; border:1px solid #dbe5ef; border-radius:18px; background:linear-gradient(115deg,#fff,#edf7f4); margin-bottom:1.2rem; box-shadow:0 5px 18px rgba(15,23,42,.045); }
.hero-kicker { color:#087f5b; font-size:.76rem; font-weight:700; letter-spacing:.13em; text-transform:uppercase; }
.hero-title { font-family:'Space Grotesk',sans-serif; font-size:2.15rem; line-height:1.1; font-weight:700; margin:.35rem 0; color:#142033; }
.hero-sub { color:#526277; font-size:.95rem; }
.metric-card { background:#fff; border:1px solid #e2e8f0; border-radius:15px; padding:1rem 1.05rem; min-height:108px; box-shadow:0 3px 12px rgba(15,23,42,.035); }
.metric-label { color:#64748b; font-size:.76rem; font-weight:700; text-transform:uppercase; letter-spacing:.06em; }
.metric-value { color:#172033; font-family:'Space Grotesk',sans-serif; font-size:1.55rem; font-weight:700; margin-top:.35rem; overflow-wrap:anywhere; }
.metric-note { color:#64748b; font-size:.78rem; margin-top:.15rem; }
.section-head { font-family:'Space Grotesk',sans-serif; font-size:1.15rem; font-weight:700; margin:.4rem 0 .75rem; color:#172033; }
div[data-testid="stMetric"] { background:#fff; border:1px solid #e2e8f0; border-radius:14px; padding:12px 14px; }
div[data-testid="stMetricLabel"] p { color:#64748b !important; }
div[data-testid="stMetricValue"] { color:#172033 !important; }
div[data-testid="stExpander"] { border:1px solid #e2e8f0; border-radius:12px; background:#fff; }
.stButton>button[kind="primary"] { background:#0f9d75; color:#fff; border:0; font-weight:700; border-radius:10px; }
.stButton>button { border-radius:10px; border-color:#cbd5e1; }
div[data-testid="stDataFrame"] { border:1px solid #e2e8f0; border-radius:12px; overflow:hidden; }
.small-muted { color:#64748b; font-size:.82rem; }
.signal-buy { display:inline-block; padding:.25rem .65rem; border-radius:99px; background:#dcfce7; color:#166534; font-size:.78rem; font-weight:700; }
.signal-watch { display:inline-block; padding:.25rem .65rem; border-radius:99px; background:#fef3c7; color:#92400e; font-size:.78rem; font-weight:700; }
.signal-avoid { display:inline-block; padding:.25rem .65rem; border-radius:99px; background:#fee2e2; color:#991b1b; font-size:.78rem; font-weight:700; }
hr { border-color:#e2e8f0 !important; }

@media (max-width:768px) {
  .block-container { padding:.8rem .65rem 1.5rem; }
  .hero { padding:1rem; border-radius:14px; }
  .hero-title { font-size:1.6rem; }
  .hero-sub { font-size:.86rem; line-height:1.45; }
  .metric-card { min-height:86px; padding:.8rem; }
  .metric-value { font-size:1.2rem; }
  .section-head { font-size:1.05rem; }
  [data-testid="stHorizontalBlock"] { flex-wrap:wrap !important; gap:.65rem !important; }
  [data-testid="stHorizontalBlock"] > [data-testid="column"] { min-width:min(100%,145px) !important; flex:1 1 145px !important; }
  [data-testid="stTabs"] [role="tablist"] { gap:.25rem; overflow-x:auto; flex-wrap:nowrap; scrollbar-width:thin; }
  [data-testid="stTabs"] button[role="tab"] { white-space:nowrap; padding:.45rem .65rem; }
  [data-testid="stDataFrame"] { max-width:100%; overflow-x:auto; }
  [data-testid="stPlotlyChart"] { width:100% !important; }
}
@media (max-width:480px) {
  .hero-title { font-size:1.4rem; }
  .metric-card { min-height:80px; }
  .metric-value { font-size:1.08rem; }
  div[data-testid="stMetric"] { padding:9px 10px; }
}
</style>
""", unsafe_allow_html=True)

# ------------------------- DATA / CONFIG -------------------------
FALLBACK_NIFTY50 = [
    "RELIANCE","TCS","HDFCBANK","ICICIBANK","INFY","ITC","SBIN","BHARTIARTL",
    "LT","AXISBANK","KOTAKBANK","HINDUNILVR","BAJFINANCE","MARUTI","SUNPHARMA",
    "TITAN","ASIANPAINT","HCLTECH","WIPRO","ULTRACEMCO","NTPC","POWERGRID",
    "ONGC","TATAMOTORS","TATASTEEL"
]
INDEX_URLS = {
    "Nifty 50": "https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv",
    "Nifty 100": "https://www.niftyindices.com/IndexConstituent/ind_nifty100list.csv",
    "Nifty 200": "https://www.niftyindices.com/IndexConstituent/ind_nifty200list.csv",
    "Nifty 500": "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
}

def load_watchlists():
    try:
        if WATCHLIST_FILE.exists():
            data = json.loads(WATCHLIST_FILE.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        pass
    return {}

def save_watchlists(data):
    WATCHLIST_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")

@st.cache_data(ttl=86400, show_spinner=False)
def fetch_index_symbols(index_name: str):
    url = INDEX_URLS[index_name]
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers, timeout=20)
    response.raise_for_status()
    from io import StringIO
    frame = pd.read_csv(StringIO(response.text))
    col = next((c for c in frame.columns if c.strip().lower() == "symbol"), None)
    if not col:
        raise ValueError("The index constituent file did not contain a Symbol column.")
    symbols = frame[col].dropna().astype(str).str.strip().str.upper().tolist()
    return list(dict.fromkeys(s for s in symbols if s and s != "NAN"))

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

@st.cache_data(ttl=300, show_spinner=False)
def get_history(ticker, period, interval):
    return yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=False)

def get_market_trend(exchange, mode):
    index_symbol = "^NSEI" if exchange == "NSE" else "^BSESN"
    interval = "15m" if mode == "Intraday" else "1d"
    period = "1mo" if mode == "Intraday" else "6mo"
    try:
        df = get_history(index_symbol, period, interval)
        if df.empty or len(df) < 50:
            return "UNKNOWN", "Insufficient index data"
        close = df["Close"]
        e20, e50, current = close.ewm(span=20).mean().iloc[-1], close.ewm(span=50).mean().iloc[-1], close.iloc[-1]
        if current > e20 > e50:
            return "BULLISH", "Index is above EMA20 and EMA50"
        if current < e20 < e50:
            return "BEARISH", "Index is below EMA20 and EMA50"
        return "NEUTRAL", "Index trend is mixed"
    except Exception as exc:
        return "UNKNOWN", f"Index data unavailable: {exc}"

def analyze_stock(symbol, exchange, period, interval, mode="Swing", market_trend_value="UNKNOWN"):
    ticker = symbol.strip().upper() + (".NS" if exchange == "NSE" else ".BO")
    try:
        df = get_history(ticker, period, interval)
    except Exception as exc:
        return None, f"Market data request failed: {exc}"
    if df is None or df.empty or len(df) < 60:
        return None, "Insufficient market data (at least 60 candles required)"
    df = df.copy()
    df["EMA20"] = df["Close"].ewm(span=20).mean()
    df["EMA50"] = df["Close"].ewm(span=50).mean()
    df["RSI"] = calculate_rsi(df["Close"])
    ema12, ema26 = df["Close"].ewm(span=12).mean(), df["Close"].ewm(span=26).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]
    df["AvgVolume"] = df["Volume"].rolling(20).mean()
    prev_close = df["Close"].shift(1)
    tr = pd.concat([(df["High"]-df["Low"]), (df["High"]-prev_close).abs(), (df["Low"]-prev_close).abs()], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(14).mean()
    latest, previous = df.iloc[-1], df.iloc[:-1].tail(20)
    required = [latest["EMA20"], latest["EMA50"], latest["RSI"], latest["AvgVolume"], latest["ATR"], latest["MACD_Hist"]]
    if any(pd.isna(x) for x in required):
        return None, "Indicator data is incomplete"
    close, ema20, ema50 = float(latest["Close"]), float(latest["EMA20"]), float(latest["EMA50"])
    rsi, volume, avg_volume, atr = float(latest["RSI"]), float(latest["Volume"]), float(latest["AvgVolume"]), float(latest["ATR"])
    if close <= 0 or atr <= 0 or avg_volume <= 0:
        return None, "Invalid price, volume or volatility data"
    previous_high, support = float(previous["High"].max()), float(previous["Low"].min())
    rsi_min, rsi_max, volume_threshold, atr_multiplier = (52,72,1.3,1.5) if mode == "Intraday" else (54,75,1.4,2.0)

    if close > ema20 > ema50: trend_score, trend_reason = 2.0, "Bullish EMA alignment"
    elif close > ema20: trend_score, trend_reason = 1.0, "Price above EMA20, but trend is not fully aligned"
    else: trend_score, trend_reason = 0.0, "Price below EMA20"

    if rsi_min <= rsi <= rsi_max: rsi_score, rsi_reason = 1.0, "RSI is in the preferred momentum range"
    elif rsi > rsi_max: rsi_score, rsi_reason = 0.0, "RSI is elevated; momentum may be overextended"
    else: rsi_score, rsi_reason = 0.0, "RSI momentum is below the preferred range"

    volume_ratio = volume / avg_volume
    if volume_ratio >= volume_threshold: volume_score, volume_reason = 1.5, "Strong volume confirmation"
    elif volume_ratio >= 1.1: volume_score, volume_reason = 0.75, "Moderate volume confirmation"
    else: volume_score, volume_reason = 0.0, "Volume confirmation is weak"

    if close > previous_high: breakout_score, breakout_reason = 2.0, "Price closed above the previous 20-period high"
    elif close >= previous_high * .98: breakout_score, breakout_reason = 1.0, "Price is approaching the previous high"
    else: breakout_score, breakout_reason = 0.0, "No confirmed breakout"

    support_distance = (close-support)/close
    if 0 <= support_distance <= .05: support_score, support_reason = 1.0, "Price is relatively close to recent support"
    elif support_distance > .05: support_score, support_reason = .5, "Price is above recent support"
    else: support_score, support_reason = 0.0, "Price is below recent support"

    macd_hist, prev_macd_hist = float(latest["MACD_Hist"]), float(df["MACD_Hist"].iloc[-2])
    if macd_hist > 0 and macd_hist > prev_macd_hist: momentum_score, momentum_reason = 1.0, "Positive and improving MACD momentum"
    elif macd_hist > 0: momentum_score, momentum_reason = .5, "Positive but weakening MACD momentum"
    else: momentum_score, momentum_reason = 0.0, "MACD momentum is not bullish"

    stop_loss = close - atr_multiplier * atr
    risk = close - stop_loss
    target = previous_high if previous_high > close else close + 2*risk
    risk_reward = (target-close)/risk if risk > 0 else 0
    if risk_reward >= 2: rr_score, rr_reason = 1.5, "Risk/reward is at least 1:2"
    elif risk_reward >= 1.5: rr_score, rr_reason = 1.0, "Risk/reward is at least 1:1.5"
    elif risk_reward >= 1: rr_score, rr_reason = .5, "Risk/reward is at least 1:1"
    else: rr_score, rr_reason = 0.0, "Risk/reward is below 1:1"

    score = round(trend_score+rsi_score+volume_score+breakout_score+support_score+momentum_score+rr_score, 1)
    market_trend = market_trend_value
    if score >= 8 and trend_score == 2 and rr_score >= 1 and market_trend == "BULLISH": signal = "BUY SETUP"
    elif score >= 5: signal = "WATCH"
    else: signal = "AVOID"
    market_reason = {
        "BEARISH":"Bearish overall market: bullish setup is not approved",
        "NEUTRAL":"Mixed overall market: wait for confirmation",
        "UNKNOWN":"Market trend unavailable: confirmation not possible",
        "BULLISH":"Bullish overall market: trend confirmation passed",
    }.get(market_trend, "Market confirmation unavailable")

    breakdown = {
        "Trend": (trend_score, 2.0, trend_reason),
        "RSI": (rsi_score, 1.0, rsi_reason),
        "Volume": (volume_score, 1.5, volume_reason),
        "Breakout": (breakout_score, 2.0, breakout_reason),
        "Support": (support_score, 1.0, support_reason),
        "MACD momentum": (momentum_score, 1.0, momentum_reason),
        "Risk / reward": (rr_score, 1.5, rr_reason),
    }
    return {
        "Symbol": symbol.upper(), "Price": round(close,2), "RSI": round(rsi,2),
        "EMA20": round(ema20,2), "EMA50": round(ema50,2), "Volume": int(volume),
        "Volume Ratio": round(volume_ratio,2), "Score": score, "Signal": signal,
        "Entry": round(close,2), "Stop Loss": round(stop_loss,2), "Target": round(target,2),
        "Support": round(support,2), "Risk Reward": round(risk_reward,2), "Mode": mode,
        "Breakdown": breakdown, "Chart": df, "Market Trend": market_trend,
        "Market Explanation": market_reason, "Ticker": ticker,
    }, None

def money(value):
    return f"₹{value:,.2f}"

def render_score(result):
    score = result["Score"]
    color = "#15803d" if score >= 8 else "#b45309" if score >= 5 else "#b91c1c"
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Technical score</div>'
        f'<div class="metric-value" style="color:{color}">{score:.1f}<span style="font-size:.95rem;color:#91a4bd"> / 10</span></div>'
        f'<div class="metric-note">{result["Signal"]} · Rule-based score, not a probability</div></div>',
        unsafe_allow_html=True,
    )

def render_stock_detail(result, key_prefix="detail"):
    a,b,c,d = st.columns(4)
    a.metric("Last price", money(result["Price"]))
    b.metric("RSI (14)", f'{result["RSI"]:.1f}')
    c.metric("EMA 20", money(result["EMA20"]))
    d.metric("EMA 50", money(result["EMA50"]))
    e,f,g,h = st.columns(4)
    e.metric("Entry reference", money(result["Entry"]))
    f.metric("Stop loss", money(result["Stop Loss"]))
    g.metric("Target reference", money(result["Target"]))
    h.metric("Risk / reward", f'1 : {result["Risk Reward"]:.2f}')
    st.caption(f'Market filter: {result["Market Trend"]} — {result["Market Explanation"]}')
    st.markdown("**Score composition**")
    breakdown = result["Breakdown"]
    cols = st.columns(4)
    for idx, (name, (points, maximum, reason)) in enumerate(breakdown.items()):
        with cols[idx % 4]:
            st.markdown(f"**{name}** · {points:g}/{maximum:g}")
            st.progress(min(max(points/maximum, 0), 1) if maximum else 0)
            st.caption(reason)
    df = result["Chart"]
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"], name="Price"))
    fig.add_trace(go.Scatter(x=df.index, y=df["EMA20"], name="EMA 20", line=dict(width=1.5, color="#38bdf8")))
    fig.add_trace(go.Scatter(x=df.index, y=df["EMA50"], name="EMA 50", line=dict(width=1.5, color="#f59e0b")))
    fig.update_layout(
        template="plotly_white",
        height=470,
        margin=dict(l=10, r=10, t=40, b=10),
        title=f'{result["Symbol"]} · {result["Mode"]} price action',
        xaxis_rangeslider_visible=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0)",
        legend=dict(orientation="h", y=1.08),
    )

    # Remove overnight and weekend gaps in intraday charts
    if result["Mode"] == "Intraday":
        fig.update_xaxes(
            rangebreaks=[
                dict(bounds=["sat", "mon"]),  # Hide weekends
                dict(
                    bounds=[15.5, 9.25],
                    pattern="hour"
                ),  # Hide outside NSE/BSE market hours
            ]
        )
    st.plotly_chart(fig, use_container_width=True, key=f"{key_prefix}_{result['Symbol']}")
    with st.expander("View full indicator data"):
        st.dataframe(df[["Open","High","Low","Close","Volume","EMA20","EMA50","RSI","MACD","MACD_Signal","ATR"]].round(2), use_container_width=True, height=500)
        st.caption(f"Showing all {len(df)} available candles")

    
    # Gemini AI analysis for each individual stock
    with st.expander("🤖 Gemini AI Stock Analysis"):
        st.caption(
            f"AI-powered analysis for {result['Symbol']} "
            "using its technical indicators and trading data."
        )

        if st.button(
            f"Generate Gemini Analysis — {result['Symbol']}",
            key=f"gemini_{key_prefix}_{result['Symbol']}"
        ):
            gemini_commentary(result)



def gemini_commentary(result):
    """Generate an AI explanation of MarketPilot's technical analysis."""
    try:
        api_key = str(
            st.secrets.get("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY", ""))
        ).strip()
    except Exception:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not api_key:
        st.error("Gemini API key is missing. Add GEMINI_API_KEY in Streamlit Secrets.")
        return

    try:
        from google import genai

        client = genai.Client(api_key=api_key)

        breakdown = result.get("Breakdown", {})
        breakdown_text = "\n".join(
            f"- {name}: {points}/{maximum}. {reason}"
            for name, (points, maximum, reason) in breakdown.items()
        )

        prompt = f"""
You are MarketPilot's stock market analysis assistant.

Analyze the following technical data for educational purposes.

STOCK: {result['Symbol']}
EXCHANGE TICKER: {result['Ticker']}
TRADING STYLE: {result['Mode']}
LATEST PRICE: ₹{result['Price']}
RSI: {result['RSI']}
EMA20: ₹{result['EMA20']}
EMA50: ₹{result['EMA50']}
VOLUME: {result['Volume']}
VOLUME RATIO: {result['Volume Ratio']}
TECHNICAL SCORE: {result['Score']}/10
APP SIGNAL: {result['Signal']}
ENTRY REFERENCE: ₹{result['Entry']}
STOP LOSS REFERENCE: ₹{result['Stop Loss']}
TARGET REFERENCE: ₹{result['Target']}
RISK/REWARD: 1:{result['Risk Reward']}
MARKET TREND: {result['Market Trend']}

SCORE BREAKDOWN:
{breakdown_text}

Write your report using these sections:

1. EXECUTIVE SUMMARY
Explain the stock's current technical condition in simple language.

2. TREND ANALYSIS
Explain EMA20, EMA50 and the overall trend.

3. MOMENTUM ANALYSIS
Interpret RSI and MACD using only the supplied information.

4. VOLUME ANALYSIS
Explain whether volume confirms the move.

5. RISK ANALYSIS
Discuss volatility, stop-loss reference and risk/reward.
Do not invent additional price levels.

6. BULLISH FACTORS
List the positive technical signals.

7. BEARISH FACTORS AND WARNINGS
List weaknesses, risks and conflicting signals.

8. FINAL AI VIEW
Give a cautious view: Bullish, Bearish or Neutral.
Explain the evidence and whether further confirmation is needed.

9. BEGINNER EXPLANATION
Explain the result in easy language.

IMPORTANT RULES:
- Use only the supplied data.
- Never invent live prices, news, fundamentals or indicators.
- Do not guarantee profits.
- Do not present the analysis as personalized financial advice.
- Clearly distinguish the app's signal from your independent assessment.
"""

        with st.spinner("Gemini is analyzing the stock..."):
            response = client.models.generate_content(
                model="gemini-3.8-flash",
                contents=prompt
            )

        if response.text:
            st.markdown(response.text)
        else:
            st.warning("Gemini returned an empty response.")

    except Exception as exc:
        st.error(f"Gemini analysis failed: {exc}")


# ------------------------- SIDEBAR -------------------------
st.sidebar.markdown("## ⚙️ Workspace")
exchange = st.sidebar.selectbox("Exchange", ["NSE", "BSE"], help="NSE uses .NS tickers; BSE uses .BO tickers through Yahoo Finance.")
mode = st.sidebar.radio("Trading style", ["Swing", "Intraday"], horizontal=True)
period, interval = ("6mo","1d") if mode == "Swing" else ("1mo","15m")
st.sidebar.divider()
st.sidebar.markdown("### Universe")
universe = st.sidebar.selectbox("Index universe", ["Nifty 50","Nifty 100","Nifty 200","Nifty 500","My Watchlist"])
st.sidebar.caption("Index members are loaded from NSE Indices when available. In BSE mode, the same constituents are queried with BSE ticker suffixes.")
watchlists = load_watchlists() or {"My Watchlist":[]}
selected_watchlist = st.sidebar.selectbox("Watchlist", list(watchlists.keys()))
with st.sidebar.expander("Manage watchlists"):
    new_name = st.text_input("New watchlist name")
    if st.button("Create watchlist"):
        name = new_name.strip()
        if name and name not in watchlists:
            watchlists[name] = []
            save_watchlists(watchlists)
            st.rerun()
        elif name:
            st.warning("That watchlist already exists.")
    symbols_text = st.text_area("Symbols (one per line)", "\n".join(watchlists.get(selected_watchlist, [])), height=110)
    if st.button("Save symbols"):
        watchlists[selected_watchlist] = list(dict.fromkeys(x.strip().upper() for x in symbols_text.replace(",", "\n").splitlines() if x.strip()))
        save_watchlists(watchlists)
        st.success("Watchlist saved.")
    csv_file = st.file_uploader("Import symbols from CSV", type=["csv"])
    if csv_file and st.button("Import CSV"):
        try:
            frame = pd.read_csv(csv_file)
            col = next((c for c in frame.columns if c.strip().lower() in {"symbol","symbols","ticker"}), frame.columns[0])
            additions = frame[col].dropna().astype(str).str.strip().str.upper().tolist()
            watchlists[selected_watchlist] = list(dict.fromkeys(watchlists.get(selected_watchlist, []) + additions))
            save_watchlists(watchlists)
            st.success(f"Imported {len(additions)} symbols.")
            st.rerun()
        except Exception as exc:
            st.error(f"CSV import failed: {exc}")

try:
    if universe == "My Watchlist":
        symbols = watchlists.get(selected_watchlist, [])
        universe_note = f"Loaded {len(symbols)} saved symbols."
    else:
        symbols = fetch_index_symbols(universe)
        universe_note = f"{universe} constituent list loaded ({len(symbols)} symbols)."
except Exception as exc:
    symbols = FALLBACK_NIFTY50 if universe == "Nifty 50" else []
    universe_note = f"Could not load official constituent list: {exc}"
    if symbols:
        universe_note += " Using a limited built-in Nifty 50 fallback list."
    else:
        universe_note += " Choose My Watchlist or retry later."

st.sidebar.caption(universe_note)
st.sidebar.caption(f"{len(symbols)} symbols ready")
scan_clicked = st.sidebar.button("▶  Run market scan", type="primary", use_container_width=True, disabled=not symbols)

# ------------------------- MAIN -------------------------
st.markdown("""
<div class="hero">
  <div class="hero-kicker">Independent market research workspace</div>
  <div class="hero-title">MarketPilot <span style="color:#6ee7b7">/</span> Trading Analyzer</div>
  <div class="hero-sub">NSE & BSE technical scanner · Nifty index universes · stock-level scorecards · risk planning</div>
</div>
""", unsafe_allow_html=True)

if "scan_results" not in st.session_state:
    st.session_state.scan_results = []
if "scan_errors" not in st.session_state:
    st.session_state.scan_errors = []

top1, top2, top3, top4 = st.columns(4)
top1.markdown(f'<div class="metric-card"><div class="metric-label">Exchange</div><div class="metric-value">{exchange}</div><div class="metric-note">Selected market</div></div>', unsafe_allow_html=True)
top2.markdown(f'<div class="metric-card"><div class="metric-label">Universe</div><div class="metric-value">{universe}</div><div class="metric-note">{len(symbols)} symbols available</div></div>', unsafe_allow_html=True)
top3.markdown(f'<div class="metric-card"><div class="metric-label">Trading mode</div><div class="metric-value">{mode}</div><div class="metric-note">{interval} candles</div></div>', unsafe_allow_html=True)
top4.markdown(f'<div class="metric-card"><div class="metric-label">Data source</div><div class="metric-value">Yahoo</div><div class="metric-note">May be delayed or unavailable</div></div>', unsafe_allow_html=True)

tab_scan, tab_single, tab_risk, tab_settings = st.tabs(["📊 Market scanner", "🔎 Stock deep dive", "🧮 Risk calculator", "ℹ️ Guide"])

with tab_scan:
    st.markdown('<div class="section-head">Market overview</div>', unsafe_allow_html=True)
    c1,c2 = st.columns([1,2])
    with c1:
        st.write(f"**{exchange} · {universe} · {mode}**")
        st.caption(universe_note)
    with c2:
        st.caption("The scan downloads historical candles sequentially. Large universes can take several minutes and may be rate-limited by Yahoo Finance.")
    if scan_clicked:
        st.session_state.scan_results = []
        st.session_state.scan_errors = []
        market_trend, market_reason = get_market_trend(exchange, mode)
        st.session_state.market_trend = market_trend
        st.session_state.market_reason = market_reason
        progress = st.progress(0, text="Preparing scan…")
        for i, symbol in enumerate(symbols):
            progress.progress((i+1)/len(symbols), text=f"Scanning {symbol} · {i+1}/{len(symbols)}")
            result, error = analyze_stock(symbol, exchange, period, interval, mode, market_trend)
            if result:
                st.session_state.scan_results.append(result)
            else:
                st.session_state.scan_errors.append((symbol,error))
        progress.empty()
        st.success(f"Scan complete · {len(st.session_state.scan_results)} stocks analyzed · {len(st.session_state.scan_errors)} skipped")
    results = st.session_state.scan_results
    if results:
        res_df = pd.DataFrame([{k:v for k,v in r.items() if k not in {"Chart","Breakdown"}} for r in results])
        res_df = res_df.sort_values("Score", ascending=False)
        buys = int((res_df["Signal"]=="BUY SETUP").sum())
        watches = int((res_df["Signal"]=="WATCH").sum())
        avoids = int((res_df["Signal"]=="AVOID").sum())
        m1,m2,m3,m4 = st.columns(4)
        m1.metric("Analyzed",len(res_df))
        m2.metric("Buy setups",buys)
        m3.metric("Watch",watches)
        m4.metric("Average score",f'{res_df["Score"].mean():.1f}/10')
        f1,f2 = st.columns([1,1])
        with f1:
            signal_filter = st.multiselect("Filter signals", ["BUY SETUP","WATCH","AVOID"], default=["BUY SETUP","WATCH","AVOID"])
        with f2:
            min_score = st.slider("Minimum score",0.0,10.0,0.0,0.5)
        shown = res_df[res_df["Signal"].isin(signal_filter) & (res_df["Score"]>=min_score)].copy()
        display_cols = ["Symbol","Price","Score","Signal","RSI","Volume Ratio","Entry","Stop Loss","Target","Support","Risk Reward"]
        st.dataframe(
            shown[display_cols].style.format({"Price":"₹{:.2f}","Score":"{:.1f}","RSI":"{:.1f}","Volume Ratio":"{:.2f}","Entry":"₹{:.2f}","Stop Loss":"₹{:.2f}","Target":"₹{:.2f}","Support":"₹{:.2f}","Risk Reward":"1:{:.2f}"}),
            use_container_width=True, hide_index=True, height=380
        )
        st.download_button("⬇ Download filtered results (CSV)", shown.to_csv(index=False).encode("utf-8"), file_name=f"{exchange}_{universe.replace(' ','_')}_{mode.lower()}_scan.csv", mime="text/csv")
        st.markdown('<div class="section-head">Stock scorecards</div>', unsafe_allow_html=True)
        result_map = {r["Symbol"]:r for r in results}
        for _, row in shown.iterrows():
            result = result_map[row["Symbol"]]
            signal = result["Signal"]
            badge = "signal-buy" if signal=="BUY SETUP" else "signal-watch" if signal=="WATCH" else "signal-avoid"
            with st.expander(f'{result["Symbol"]}  ·  {result["Score"]:.1f}/10  ·  {signal}  ·  {money(result["Price"])}'):
                left,right = st.columns([1,3])
                with left:
                    render_score(result)
                with right:
                    st.markdown(f'<div class="{badge}">{signal}</div>', unsafe_allow_html=True)
                    st.caption(result["Market Explanation"])
                    st.write("**Score breakdown**")
                    bcols = st.columns(4)
                    for j,(name,(points,maximum,reason)) in enumerate(result["Breakdown"].items()):
                        with bcols[j%4]:
                            st.markdown(f"**{name}: {points:g}/{maximum:g}**")
                            st.progress(min(points/maximum,1) if maximum else 0)
                            st.caption(reason)
                st.markdown("**Trade planning references**")
                q1,q2,q3,q4 = st.columns(4)
                q1.metric("Entry",money(result["Entry"]))
                q2.metric("Stop loss",money(result["Stop Loss"]))
                q3.metric("Target",money(result["Target"]))
                q4.metric("Risk / reward",f'1:{result["Risk Reward"]:.2f}')
                st.caption("These are rule-derived reference levels, not guaranteed execution prices or recommendations.")
                with st.expander("Open chart and indicator details"):
                    render_stock_detail(result, "scan")
    else:
        st.info("Choose an exchange and universe in the sidebar, then select **Run market scan**.")
    if st.session_state.scan_errors:
        with st.expander(f"Skipped symbols ({len(st.session_state.scan_errors)})"):
            st.dataframe(pd.DataFrame(st.session_state.scan_errors,columns=["Symbol","Reason"]),use_container_width=True,hide_index=True)

with tab_single:
    st.markdown('<div class="section-head">Analyze an individual stock</div>', unsafe_allow_html=True)
    one,two = st.columns([2,1])
    with one:
        single_symbol = st.text_input("Stock symbol (without .NS or .BO)", value="RELIANCE", key="single_symbol").strip().upper()
    with two:
        st.write("")
        st.write("")
        analyze_clicked = st.button("Analyze stock", type="primary", use_container_width=True)
    if analyze_clicked and single_symbol:
        mt,mr = get_market_trend(exchange,mode)
        with st.spinner(f"Fetching {single_symbol} data…"):
            one_result, one_error = analyze_stock(single_symbol,exchange,period,interval,mode,mt)
        if one_result:
            st.session_state.single_result = one_result
        else:
            st.error(one_error)
    one_result = st.session_state.get("single_result")
    if one_result:
        x,y = st.columns([1,3])
        with x:
            render_score(one_result)
            st.markdown(f'**Signal:** {one_result["Signal"]}')
            st.caption(one_result["Market Explanation"])
        with y:
            render_stock_detail(one_result, "single")
        with st.expander("Optional Gemini commentary", expanded=False):
            st.caption("AI-generated explanation of the technical data. It can be wrong and is not a trade instruction.")
            if st.button("Generate Gemini commentary", key="gemini_single"):
                gemini_commentary(one_result)
    else:
        st.caption("Enter a ticker symbol and select Analyze stock.")

with tab_risk:
    st.markdown('<div class="section-head">Position sizing & risk planner</div>', unsafe_allow_html=True)
    st.caption("For a hypothetical long position. This calculator does not place orders.")
    a,b,c = st.columns(3)
    capital = a.number_input("Trading capital (₹)",min_value=1000.0,value=100000.0,step=5000.0)
    risk_pct = b.number_input("Capital risk per trade (%)",min_value=.1,max_value=5.0,value=1.0,step=.1)
    entry = c.number_input("Entry price (₹)",min_value=.01,value=100.0,step=1.0)
    d,e = st.columns(2)
    stop = d.number_input("Stop-loss price (₹)",min_value=.01,value=98.0,step=1.0)
    target_rr = e.selectbox("Target reward/risk", [1.5,2.0,2.5,3.0],index=1)
    if st.button("Calculate position size",type="primary"):
        if stop >= entry:
            st.error("For a long position, stop-loss must be below entry.")
        else:
            risk_amount = capital*risk_pct/100
            per_share = entry-stop
            qty = int(risk_amount/per_share)
            investment = qty*entry
            max_loss = qty*per_share
            target_price = entry+target_rr*per_share
            r1,r2,r3,r4 = st.columns(4)
            r1.metric("Quantity",f"{qty:,} shares")
            r2.metric("Investment",money(investment))
            r3.metric("Planned max loss",money(max_loss))
            r4.metric("Target price",money(target_price))
            st.caption(f"Risk budget: {money(risk_amount)} · Estimated reward at target: {money(qty*(target_price-entry))}")
            if investment > capital:
                st.warning("The calculated position value exceeds the capital entered. Consider reducing quantity; brokerage, taxes and slippage are excluded.")

with tab_settings:
    st.markdown('<div class="section-head">How to use MarketPilot</div>', unsafe_allow_html=True)
    st.markdown("""
    - **Exchange:** Select NSE or BSE. Yahoo Finance symbols use `.NS` and `.BO` respectively.
    - **Universe:** Select Nifty 50/100/200/500 to load constituents from NSE Indices, or use a saved watchlist.
    - **Trading style:** Swing uses daily candles; Intraday uses 15-minute candles when Yahoo makes them available.
    - **Scanner:** Run the scan, filter by signal/score, expand a stock card for its score breakdown and trade-planning references, and export CSV.
    - **Gemini:** Add `GEMINI_API_KEY` to the `.env` file in this folder to enable optional commentary on a single-stock analysis.

    **Scoring model (maximum 10):** Trend 2, RSI 1, Volume 1.5, Breakout 2, Support 1, MACD momentum 1, Risk/reward 1.5. The BUY SETUP label additionally requires a score of at least 8, full bullish EMA alignment, sufficient risk/reward and a bullish broad-market filter.

    **Data limitations:** This app uses Yahoo Finance for historical market data. Data may be delayed, incomplete, rate-limited or unavailable, especially for BSE tickers and intraday intervals. Nifty index constituent files are retrieved from NSE Indices and may fail if their website blocks requests. For BSE mode, the app attempts to query the same constituent companies using BSE `.BO` symbols; this does not make the Nifty indices BSE indices.

    **Important:** This is an educational technical-analysis tool, not investment advice. Scores are rule-based indicators, not probabilities of profit. It does not connect to a broker or execute trades.
    """)

st.divider()
st.caption(f"MarketPilot · NSE + BSE · Updated {datetime.now().strftime('%d %b %Y, %H:%M')} · Broker independent")
