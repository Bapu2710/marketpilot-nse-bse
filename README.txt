MARKETPILOT — NSE + BSE AI TRADING ANALYZER
===========================================

ARCH LINUX INSTALLATION
1. Extract this ZIP.
2. Open a terminal in the NSE_AI_Trading_Analyzer folder.
3. Install system Python if needed:
     sudo pacman -S --needed python python-pip
4. Run:
     chmod +x install.sh start.sh
     ./install.sh
5. Start:
     ./start.sh
6. Open http://localhost:8501

VS CODE
- Open the extracted NSE_AI_Trading_Analyzer folder in VS Code.
- Terminal > New Terminal.
- Run ./install.sh once, then ./start.sh whenever you want to use it.

GEMINI (OPTIONAL)
- Open .env in VS Code (created by install.sh).
- Set GEMINI_API_KEY=your_key_here
- Save and restart with ./start.sh.
- Gemini commentary is available in the Single Stock Analysis tab.
- Do not share your API key or commit .env to Git.

FEATURES
- NSE and BSE ticker mode (.NS / .BO via Yahoo Finance)
- Nifty 50 / 100 / 200 / 500 constituent list retrieval from NSE Indices
- Saved watchlists and CSV import
- Swing and intraday modes
- Rule-based technical score out of 10
- Score breakdown and explanation cards
- Candlestick chart with EMA20 / EMA50
- RSI, MACD, ATR, volume ratio and support / target references
- CSV export
- Position sizing calculator
- Optional Gemini commentary

DATA / LIMITATIONS
- Historical data is retrieved from Yahoo Finance and may be delayed, incomplete,
  rate-limited or unavailable. BSE and intraday data coverage can vary.
- Nifty index constituents are fetched from NSE Indices at runtime. If NSE Indices
  blocks the request, use a saved watchlist or retry later.
- In BSE mode, the app attempts to retrieve BSE (.BO) quotes for the same companies
  in the selected Nifty constituent universe. Nifty indices themselves are NSE indices.
- This app is independent of brokers and does not place trades.
- Scores are technical rules, not probabilities of profit or investment advice.

PYTHON
Use a current supported Python release. If your distribution's latest Python version
causes third-party package compatibility issues, use a compatible Python version
provided by your Arch setup and recreate .venv before installing.
