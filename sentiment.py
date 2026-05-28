"""
Sentiment analysis using FinBERT (ProsusAI/finbert).
Falls back to VADER if the model isn't downloaded yet.

First run:  model is auto-downloaded from HuggingFace (~500 MB, one-time).
Subsequent runs: loaded from local cache — instant startup.

GPU:  automatically used if available; CPU works fine for this use-case.
"""

import warnings
warnings.filterwarnings("ignore")

# ── Try FinBERT first ──────────────────────────────────────────────────────────
_finbert = None
_tokenizer = None
_USE_FINBERT = False

def _load_finbert():
    """Lazy-load FinBERT on first use so Streamlit startup stays fast."""
    global _finbert, _tokenizer, _USE_FINBERT
    if _USE_FINBERT:
        return True
    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        import torch

        model_name = "ProsusAI/finbert"
        _tokenizer = AutoTokenizer.from_pretrained(model_name)
        _model     = AutoModelForSequenceClassification.from_pretrained(model_name)
        _model.eval()

        # Store model + device on the tokenizer object for convenience
        _finbert = (_model, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        _model.to(_finbert[1])
        _USE_FINBERT = True
        return True
    except Exception:
        return False


def _finbert_score(text: str) -> dict:
    """Run FinBERT inference on a single text string."""
    import torch
    model, device = _finbert

    # FinBERT max input = 512 tokens; truncate long texts
    inputs = _tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits
        probs  = torch.softmax(logits, dim=-1).squeeze().cpu().tolist()

    # FinBERT label order: positive=0, negative=1, neutral=2
    label_order = ["positive", "negative", "neutral"]
    scores = dict(zip(label_order, probs))

    best_label = max(scores, key=scores.get)
    confidence = scores[best_label]

    # Map to a compound-like score in [-1, +1] for chart compatibility
    compound = scores["positive"] - scores["negative"]

    return {
        "compound":   round(compound,    4),
        "pos":        round(scores["positive"], 4),
        "neg":        round(scores["negative"], 4),
        "neu":        round(scores["neutral"],  4),
        "label":      best_label,
        "confidence": round(confidence, 4),
        "engine":     "FinBERT",
    }


# ── VADER fallback ─────────────────────────────────────────────────────────────
_vader = None

def _load_vader():
    global _vader
    if _vader is None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        _vader = SentimentIntensityAnalyzer()
        # Finance-domain lexicon boosts
        boosts = {
            "bullish": 2.0,  "rally":       1.5,  "breakout":    1.5,
            "surge":   1.5,  "beat":        1.2,  "outperform":  1.5,
            "accumulate": 1.0, "upside":    1.0,  "recovery":    1.0,
            "profit":  1.0,  "dividend":   0.8,  "growth":      0.8,
            "bearish": -2.0, "crash":      -2.0, "selloff":    -1.5,
            "plunge": -1.5,  "bleed":      -1.5, "slump":      -1.2,
            "downgrade": -1.5, "miss":     -1.0, "underperform":-1.5,
            "loss":   -1.0,  "cut":        -0.8, "risk":       -0.5,
        }
        for word, score in boosts.items():
            _vader.lexicon[word] = score


def _vader_score(text: str) -> dict:
    _load_vader()
    s = _vader.polarity_scores(text)
    compound = s["compound"]
    return {
        "compound":   round(compound,   4),
        "pos":        round(s["pos"],   4),
        "neg":        round(s["neg"],   4),
        "neu":        round(s["neu"],   4),
        "label":      get_sentiment_label(compound),
        "confidence": None,
        "engine":     "VADER",
    }


# ── Public API ─────────────────────────────────────────────────────────────────
def analyze_sentiment(text: str) -> dict:
    """
    Score a single text string.
    Uses FinBERT if available, otherwise VADER.

    Returns:
        compound   : float in [-1, +1]
        pos/neg/neu: float probabilities
        label      : 'positive' | 'negative' | 'neutral'
        confidence : float (FinBERT only, else None)
        engine     : 'FinBERT' | 'VADER'
    """
    if _load_finbert():
        try:
            return _finbert_score(text)
        except Exception:
            pass   # fall through to VADER on any inference error
    return _vader_score(text)


def analyze_batch(texts: list[str], batch_size: int = 16) -> list[dict]:
    """
    Score a list of texts efficiently.
    FinBERT: batched GPU/CPU inference (much faster than one-by-one).
    VADER  : falls back to sequential scoring.
    """
    if not _load_finbert():
        return [_vader_score(t) for t in texts]

    import torch
    model, device = _finbert
    results = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        inputs = _tokenizer(
            batch,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = model(**inputs).logits
            probs  = torch.softmax(logits, dim=-1).cpu().tolist()

        label_order = ["positive", "negative", "neutral"]
        for prob_row in probs:
            scores     = dict(zip(label_order, prob_row))
            best_label = max(scores, key=scores.get)
            compound   = scores["positive"] - scores["negative"]
            results.append({
                "compound":   round(compound,               4),
                "pos":        round(scores["positive"],     4),
                "neg":        round(scores["negative"],     4),
                "neu":        round(scores["neutral"],      4),
                "label":      best_label,
                "confidence": round(scores[best_label],    4),
                "engine":     "FinBERT",
            })
    return results


def get_active_engine() -> str:
    """Returns which engine is currently active."""
    _load_finbert()
    return "FinBERT" if _USE_FINBERT else "VADER (FinBERT not loaded)"


def get_sentiment_label(compound: float) -> str:
    if compound >= 0.05:
        return "positive"
    elif compound <= -0.05:
        return "negative"
    return "neutral"


def get_emoji(label: str) -> str:
    return {"positive": "🟢", "negative": "🔴", "neutral": "⚪"}.get(label, "⚪")
