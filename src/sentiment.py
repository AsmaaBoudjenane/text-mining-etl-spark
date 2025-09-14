# src/sentiment.py
try:
    from textblob import TextBlob
except Exception:
    TextBlob = None

def analyze_sentiment_textblob(text: str) -> str:
    if TextBlob is None:
        return "neutral"
    try:
        p = TextBlob(str(text)).sentiment.polarity
        if p > 0.1: return "positive"
        if p < -0.1: return "negative"
        return "neutral"
    except:
        return "neutral"
