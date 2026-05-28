# 📡 Sentiment Pulse — Real-Time Market Sentiment Dashboard

A Streamlit dashboard that aggregates posts from **Reddit**, **Twitter/X** (mock), and **MoneyControl**, runs VADER sentiment analysis with finance-domain boosts, and visualises results in real time.

---

## 🚀 Quick Start

```bash
# 1. Clone / download the project folder
cd sentiment_dashboard

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 🔑 API Keys (optional — mock data works out of the box)

| Source | How to get |
|--------|-----------|
| **Reddit** | Create an app at [reddit.com/prefs/apps](https://www.reddit.com/prefs/apps) → Script type |
| **Twitter/X** | [developer.twitter.com](https://developer.twitter.com) — requires paid Basic ($100/mo) or above |
| **MoneyControl** | No key needed — scraped directly |

Copy `.env.example` → `.env` and fill in your keys, **or** enter them in the sidebar at runtime.

---

## 📁 Project Structure

```
sentiment_dashboard/
├── app.py            ← Main Streamlit dashboard
├── fetchers.py       ← Reddit / Twitter / MoneyControl data fetchers
├── sentiment.py      ← VADER-based sentiment engine
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🧠 How It Works

```
User enters query (e.g. "Nifty 50")
        ↓
Fetchers pull posts from Reddit / Twitter / MoneyControl
        ↓
VADER sentiment engine scores each post
(compound: -1.0 negative → +1.0 positive)
        ↓
Streamlit renders KPIs, charts, live feed
        ↓
Auto-refresh every N seconds (optional)
```

---

## 💡 Upgrade Ideas (for your portfolio)

- **Swap VADER for FinBERT** — finance-tuned transformer, far more accurate
- **Add a PostgreSQL / SQLite store** — persist posts across refreshes, plot long-term trends
- **Email / Telegram alerts** — notify when sentiment crosses a threshold
- **Deploy on Streamlit Community Cloud** — free hosting, shareable link
- **Add NSE live price via `yfinance`** — overlay price with sentiment on the same chart

---

## 🛠 Tech Stack

| Layer | Library |
|-------|---------|
| UI | Streamlit, Plotly |
| Sentiment | VADER + finance lexicon |
| Reddit API | PRAW |
| Scraping | BeautifulSoup, Requests |
| Data | Pandas |
