# Deploy MarketPilot on Streamlit Community Cloud (free)

## Repository layout

Keep `app.py`, `requirements.txt`, and `.streamlit/config.toml` at the repository root.
This package is already arranged that way.

## GitHub

1. Create a new **public** GitHub repository named `marketpilot-nse-bse`.
2. Upload the contents of this folder (not the parent folder) to the repository root.
3. Do not upload `.env`, API keys, or local virtual environments.

## Streamlit Community Cloud

1. Sign in at https://share.streamlit.io/ using GitHub.
2. Authorize Streamlit to access the public repository.
3. Click **Create app** / **Deploy an app**.
4. Select repository `YOUR_GITHUB_USERNAME/marketpilot-nse-bse`.
5. Branch: `main`.
6. Main file path: `app.py`.
7. In Advanced settings, select Python 3.12.
8. If Gemini commentary is needed, add this in the Secrets box:

   GEMINI_API_KEY = "your_actual_key"

   Gemini is optional; leave Secrets empty if not using it.
9. Click **Deploy**.

## Free-tier notes

- Community Cloud is free, but apps with no traffic for 12 hours hibernate.
  The next visitor can wake the app; first load may take time.
- It is not a guaranteed 24/7 always-on host.
- Local files on the app container are not durable storage. The app's JSON watchlist
  file may reset after a rebuild/restart/redeployment. Export important watchlists
  as CSV and keep a local backup.
- Yahoo Finance and NSE Indices are external data sources; rate limits, delays,
  blocks, or missing data can affect results.
- This app is an analysis dashboard; it does not place broker trades.

Official guide: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
