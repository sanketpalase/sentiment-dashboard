"""
Data fetchers for Reddit, Twitter (mock), and MoneyControl.

Real APIs: set REDDIT_CLIENT_ID / REDDIT_CLIENT_SECRET in .env
           or pass through the Streamlit sidebar.
Twitter:   Free tier is heavily restricted — mock data is used by default.
           Replace with tweepy if you have a Bearer Token.
MoneyControl: Scraped via BeautifulSoup (no key needed).
"""

import os
import random
import requests
from datetime import datetime, timedelta
from bs4 import BeautifulSoup

# ── Reddit ─────────────────────────────────────────────────────────────────────
REDDIT_MOCK = [
    "Nifty 50 showing strong bullish momentum today. Great time to accumulate.",
    "Market crashed 2% — panic selling everywhere. This is ugly.",
    "Sensex holding steady despite global headwinds. Resilient market.",
    "IT sector down sharply. Infosys and TCS both bleeding.",
    "PSU banks looking very attractive at current valuations. Adding more.",
    "FIIs sold ₹4,500 crore today. That's concerning for the short term.",
    "SIP investment is the best strategy for retail investors in this volatility.",
    "Retail investors getting slaughtered while institutions accumulate cheaply.",
    "RBI policy unchanged — markets cheered with a 1.5% rally.",
    "Q3 earnings season starting strong. HDFC Bank beats estimates comfortably.",
    "Crude oil spike is a big headache for India. CAD could worsen.",
    "Smallcap index up 3% today. The bull run continues!",
    "Markets are flat. Nothing to do but wait for cues from the US Fed.",
    "Auto sector recovering well. Tata Motors up 6% on EV news.",
    "Mid-cap mutual funds giving 20%+ returns this year. Very happy.",
    "Short the market here — this rally is fake and will reverse hard.",
    "Gold hitting all-time highs again. Smart money moving to safety.",
    "Budget disappointed. No big bang reforms. Markets will correct.",
    "Technical analysis says Nifty will reach 25,000 by year end.",
    "Stop-loss triggered again. Trading is harder than it looks.",
]

def fetch_reddit(query: str, limit: int = 10, client_id: str = "", client_secret: str = "") -> list:
    """
    Fetch Reddit posts via PRAW if credentials provided, else use mock data.
    """
    posts = []

    if client_id and client_secret:
        try:
            import praw
            reddit = praw.Reddit(
                client_id=client_id,
                client_secret=client_secret,
                user_agent="SentimentDashboard/1.0",
            )
            for submission in reddit.subreddit("india+IndiaInvestments+stocks+NSEIndia").search(
                query, limit=limit, sort="new"
            ):
                posts.append({
                    "source": "Reddit",
                    "text": submission.title + (" — " + submission.selftext[:200] if submission.selftext else ""),
                    "timestamp": datetime.utcfromtimestamp(submission.created_utc),
                    "url": f"https://reddit.com{submission.permalink}",
                    "score": submission.score,
                })
            return posts
        except Exception as e:
            pass  # fall through to mock

    # Mock fallback
    sample = random.sample(REDDIT_MOCK, min(limit, len(REDDIT_MOCK)))
    for i, text in enumerate(sample):
        posts.append({
            "source": "Reddit",
            "text": text,
            "timestamp": datetime.now() - timedelta(minutes=random.randint(1, 240)),
            "url": "#",
            "score": random.randint(10, 500),
        })
    return posts


# ── Twitter mock (X API is paid — replace with tweepy if you have a token) ────
TWITTER_MOCK = [
    f"$NIFTY breaking out of a falling wedge pattern! 🚀 #trading #NSE",
    "Bought more Reliance today. Conviction play for 3 years. #LongTerm",
    "FII outflow continues. Market will fall further. Protect capital! #Bears",
    "SEBI cracking down on pump and dump schemes. Healthy for markets.",
    "My portfolio is up 30% YTD. Stay invested, ignore noise. #SIP",
    "Zerodha down during market open again!? Absolute disaster 😤 #trading",
    "Biggest mistake traders make: averaging down in a downtrend.",
    "Rupee at all-time low vs USD. Importers bleeding. #forex #USDINR",
    "Tata Group stocks are the safest bet in uncertain times. #TATA",
    "Never trade with borrowed money. Lesson learnt the hard way. 📉",
    "Nifty Bank chart looking like a textbook double-bottom setup here.",
    "Inflation data came in higher than expected. Rate hike fears are back.",
    "SBI stock finally breaking out after months of consolidation! #PSU",
    "Derivative expiry week — expect wild swings. Trade carefully.",
    "Warren Buffett: be greedy when others are fearful. Loading up. 💰",
    "Circuit breaker hit on this penny stock. Red flags everywhere.",
    "Quarterly GDP numbers beat estimates! Bullish for equities #India",
    "Crypto is crashing again. Stick to fundamentals, stick to equities.",
    "HDFC merger integration going smoother than expected. Positive sign.",
    "Power sector stocks on fire! IEX, NTPC, CESC all up 5%+ today ⚡",
]

def fetch_twitter_mock(query: str, limit: int = 10) -> list:
    """
    Returns mock Twitter/X posts. Replace with tweepy for real data.
    """
    sample = random.sample(TWITTER_MOCK, min(limit, len(TWITTER_MOCK)))
    posts = []
    for text in sample:
        posts.append({
            "source": "Twitter",
            "text": text,
            "timestamp": datetime.now() - timedelta(minutes=random.randint(1, 180)),
            "url": "#",
            "score": random.randint(1, 1000),
        })
    return posts


# ── MoneyControl scraper ───────────────────────────────────────────────────────
MONEYCONTROL_MOCK = [
    "Sensex rallies 400 points on positive global cues; Nifty above 22,500.",
    "Broader market under pressure; midcap, smallcap indices fall up to 2%.",
    "RBI holds repo rate steady at 6.5%; accommodative stance maintained.",
    "India's GDP growth projected at 7.2% for FY25 by IMF.",
    "FII selling pressure mounts; DIIs absorb ₹6,200 crore in equities.",
    "Auto stocks surge after record monthly sales data from Maruti, Hyundai.",
    "IT sector faces headwinds as US recession fears mount — analysts cautious.",
    "PSU bank index hits 52-week high on improved asset quality numbers.",
    "Oil marketing companies slump as crude prices surge past $90/barrel.",
    "SEBI proposes new F&O regulations to curb retail investor losses.",
    "Adani Group stocks under pressure after short-seller report resurfaces.",
    "Infosys Q3 results: net profit up 12% YoY, guidance maintained.",
    "FMCG sector sees volume growth revival in rural markets: Nielsen report.",
    "Power sector stocks surge on government's 500 GW renewable energy push.",
    "India's forex reserves rise $3.2 billion to touch $620 billion.",
]

def fetch_moneycontrol(query: str, limit: int = 10) -> list:
    """
    Scrape MoneyControl news headlines. Falls back to mock on failure.
    """
    posts = []
    try:
        url = f"https://www.moneycontrol.com/news/business/markets/"
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }
        resp = requests.get(url, headers=headers, timeout=8)
        if resp.status_code == 200:
            soup = BeautifulSoup(resp.text, "html.parser")
            headlines = soup.select("li.clearfix h2") or soup.select(".news_list li h2")
            for h in headlines[:limit]:
                text = h.get_text(strip=True)
                if len(text) > 20:
                    posts.append({
                        "source": "MoneyControl",
                        "text": text,
                        "timestamp": datetime.now() - timedelta(minutes=random.randint(5, 360)),
                        "url": "#",
                        "score": 0,
                    })
            if posts:
                return posts
    except Exception:
        pass

    # Mock fallback
    sample = random.sample(MONEYCONTROL_MOCK, min(limit, len(MONEYCONTROL_MOCK)))
    for text in sample:
        posts.append({
            "source": "MoneyControl",
            "text": text,
            "timestamp": datetime.now() - timedelta(minutes=random.randint(5, 360)),
            "url": "#",
            "score": 0,
        })
    return posts
