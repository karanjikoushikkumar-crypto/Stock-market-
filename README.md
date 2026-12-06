# Swing Research Lab V10

Mobile-friendly Streamlit research website. Educational and paper-analysis only.

## V10 features
- Attempts to load the official NSE main-board equity list and optional SME equity list dynamically.
- BSE stock universe through upload of the current official BSE equity scrip-master CSV.
- Searchable stock universe and batched scanner, with CSV/Markdown exports.
- Optional AI explanations of available company data through OpenAI API.
- Company technical and available fundamental snapshot.
- Candlestick, SMA20/50/200, RSI and MACD charts.
- Risk metrics, historical moving-average backtest, hypothetical paper portfolio, watchlist, news headlines.
- Missing data is shown as unavailable rather than estimated.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Optional AI setup
In Streamlit Community Cloud app settings → Secrets, add:
```toml
OPENAI_API_KEY = "your-key"
OPENAI_MODEL = "gpt-4.1-mini"
```
Do not commit API keys to GitHub or share them in chat. The app works without AI configured.

## Android update
1. Download and extract this ZIP.
2. In your existing GitHub repository, replace `app.py`, `requirements.txt`, and `README.md`.
3. Commit the changes.
4. Open your Streamlit Community Cloud app and wait for redeployment.
5. Keep using the same app URL.

## Important stock-universe note
NSE universe retrieval uses the exchange's published equity and optional SME CSV registers. If automatic download is blocked, upload the CSV from NSE's Securities Available for Trading page. For BSE, upload its current official equity scrip-master CSV. An exchange list is a listing catalogue; Yahoo Finance may not provide price history for every listed instrument. Scanner runs are batched to reduce timeouts and rate limits, so the entire universe is not necessarily analysed in one click.

## Limitations and safety
Yahoo Finance/yfinance data may be delayed, missing, incomplete, or mapped incorrectly. Fundamental fields vary by provider. Technical observations are not forecasts or recommendations. Backtests are simplified historical illustrations and omit some real-world costs and biases. This tool is for education and hypothetical paper analysis only; it has no broker API, credentials, order placement, or automated trading.
