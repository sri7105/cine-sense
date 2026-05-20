from transformers import pipeline
import numpy as np
import re
import unicodedata


# Multilingual sentiment (100+ languages including Malayalam, Hindi, Tamil, etc.)
sentiment_model = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-xlm-roberta-base-sentiment",
    tokenizer="cardiffnlp/twitter-xlm-roberta-base-sentiment",
)

# Map HuggingFace label ids if the pipeline returns LABEL_0 / LABEL_1 / LABEL_2
_SENTIMENT_LABELS = {
    "label_0": "negative",
    "label_1": "neutral",
    "label_2": "positive",
    "negative": "negative",
    "neutral": "neutral",
    "positive": "positive",
}

ASPECT_KEYWORDS = {
    "acting": [
        "acting", "performance", "actor", "actress", "cast", "portrayal",
        "അഭിനയ", "നടിപ്പ്", "നടൻ", "നടി", "നടന്", "നടിക",
    ],
    "story": [
        "story", "plot", "screenplay", "narrative", "storyline",
        "കഥ", "തിരക്കഥ", "ഗതി", "കഥാഗതി",
    ],
    "music": [
        "music", "bgm", "soundtrack", "score", "songs",
        "സംഗീത", "ഗാന", "ബിജിഎം", "സംഗീതം",
    ],
    "direction": [
        "direction", "director", "directed", "filmmaking",
        "സംവിധാന", "ദർശന",
    ],
    "visuals": [
        "visuals", "cinematography", "vfx", "effects", "shots",
        "ദൃശ്യ", "ചിത്രീകരണ", "ക്യാമറ",
    ],
}


def _unicode_letters(text):
    """All Unicode letter characters (Latin, Malayalam, Tamil, Hindi, etc.)."""
    return [c for c in text if unicodedata.category(c).startswith("L")]


def _is_latin_letter(char):
    try:
        return "LATIN" in unicodedata.name(char)
    except ValueError:
        return char.isascii() and char.isalpha()


def _is_mostly_latin(text):
    letters = _unicode_letters(text)
    if not letters:
        return False
    latin = sum(1 for c in letters if _is_latin_letter(c))
    return latin / len(letters) > 0.55


def normalize_sentiment_label(label):
    key = (label or "").lower().strip()
    return _SENTIMENT_LABELS.get(key, key)


def split_sentences(review):
    # English + common Malayalam clause separators
    pattern = (
        r"but|and|even though|although|while|however|notably|"
        r"പക്ഷേ|ആന്|എങ്കിലും|ഒപ്പം|"
        r",|\.|!|\?"
    )
    parts = re.split(pattern, review, flags=re.IGNORECASE)
    return [p.strip() for p in parts if p.strip()]


def detect_aspect(sentence):
    lowered = sentence.lower()
    for aspect, words in ASPECT_KEYWORDS.items():
        for w in words:
            if w in lowered or w in sentence:
                return aspect
    return None


def sentiment_to_rating(label, score):
    """
    XLM-RoBERTa (cardiffnlp) returns: negative | neutral | positive + confidence.
    Map to a 0–5 star-style rating for the app UI.
    """
    label = (label or "").lower()
    score = float(score)

    if label == "positive":
        rating = 3.0 + (score * 2.0)   # ~3.0–5.0
    elif label == "negative":
        rating = 2.0 - (score * 2.0)   # ~0.0–2.0
    else:
        rating = 2.5                   # neutral

    rating = max(0.0, min(5.0, rating))
    return float(round(rating, 1))


def analyze_long_text(text):
    """
    Splits long reviews into word-based chunks (~80 words each) to avoid
    truncation, runs XLM-RoBERTa on each chunk, and averages ratings.
    """
    text = (text or "").strip()
    if not text:
        return {"label": "neutral", "score": 0.5, "rating": 2.5}

    words = text.split()
    chunk_size = 80
    chunks = [
        " ".join(words[i : i + chunk_size])
        for i in range(0, len(words), chunk_size)
    ] or [text]

    ratings = []
    confidences = []
    for chunk in chunks:
        result = sentiment_model(chunk)[0]
        label = normalize_sentiment_label(result["label"])
        score = result["score"]
        ratings.append(sentiment_to_rating(label, score))
        confidences.append(score)

    avg_rating = float(round(np.mean(ratings), 1))
    avg_confidence = float(np.mean(confidences))

    if avg_rating >= 4.0:
        label = "positive"
    elif avg_rating >= 2.5:
        label = "neutral"
    else:
        label = "negative"

    return {"label": label, "score": avg_confidence, "rating": avg_rating}


def detect_spam(review):
    spam_score = 0
    text = review.lower()

    if review.count("!") > 4:
        spam_score += 1

    words = text.split()
    if len(words) > 5:
        unique_words = set(words)
        if len(unique_words) < len(words) * 0.5:
            spam_score += 1

    if sum(1 for c in review if c.isupper()) > len(review) * 0.5:
        spam_score += 1

    promo_words = ["buy now", "watch now", "subscribe", "click here"]
    for p in promo_words:
        if p in text:
            spam_score += 1

    if re.search(r'(.)\1{3,}', text):
        spam_score += 1

    return spam_score >= 2


def is_meaningless(text):
    """Detects if a review is gibberish or lacks any substance (all languages)."""
    text = text.strip()

    common_short_words = {
        "good", "bad", "nice", "okay", "ok", "cool", "wow", "avg", "meh", "yes", "no", "hi", "hey",
        "നല്ലത്", "നല്ല", "മോശം", "കൊള്ളാം", "സൂപ്പർ", "അടിപൊളി",
    }
    letters = _unicode_letters(text)
    if len(letters) < 1:
        return True, "A review must contain letters or words."

    if len(text) < 2:
        return True, "Your review is too short to be meaningful."
    if len(text) < 3 and text.lower() not in common_short_words and text not in common_short_words:
        return True, "Please provide a more descriptive review."

    if re.search(r"(.)\1{4,}", text):
        return True, "Your review contains too many repeated characters."

    # Latin-only gibberish heuristics (do not apply to Malayalam / other scripts)
    if _is_mostly_latin(text):
        latin = "".join(c for c in letters if _is_latin_letter(c))
        lower = latin.lower()

        if re.search(r"[asdfghjkl]{8,}|[qwertyuiop]{8,}|[zxcvbnm]{8,}", lower):
            return True, "Please provide a review with actual words."

        if len(latin) > 4:
            vowels = len(re.findall(r"[aeiouy]", lower))
            vowel_ratio = vowels / len(latin)
            if vowel_ratio < 0.05 or vowel_ratio > 0.9:
                return True, "The text seems to be gibberish. Please write a proper review."

    return False, None


def analyze(review):

    meaningless, msg = is_meaningless(review)
    if meaningless:
        return {
            "rating": 0,
            "sentiment": "meaningless",
            "aspects": {},
            "is_spam": False,
            "is_meaningless": True,
            "message": f"⚠️ {msg}"
        }

    if detect_spam(review):
        return {
            "rating": 0,
            "sentiment": "spam",
            "aspects": {},
            "is_spam": True,
            "is_meaningless": False,
            "message": "⚠️ This review was flagged as spam and will not affect ratings."
        }

    sentences = split_sentences(review)
    aspect_scores = {}

    for s in sentences:
        aspect = detect_aspect(s)
        if not aspect:
            continue

        result = analyze_long_text(s)
        rating = result.get("rating", sentiment_to_rating(result["label"], result["score"]))
        aspect_scores.setdefault(aspect, []).append(rating)

    aspect_ratings = {}
    for aspect, scores in aspect_scores.items():
        aspect_ratings[aspect] = float(round(np.mean(scores), 1))

    # Fallback: no aspects detected — analyze full review
    if not aspect_ratings:
        result = analyze_long_text(review)
        overall = result.get("rating", sentiment_to_rating(result["label"], result["score"]))
        aspect_ratings["overall"] = overall

    overall_rating = float(round(np.mean(list(aspect_ratings.values())), 1))

    if overall_rating >= 4:
        sentiment = "positive"
    elif overall_rating >= 2.5:
        sentiment = "neutral"
    else:
        sentiment = "negative"

    return {
        "rating": overall_rating,
        "sentiment": sentiment,
        "aspects": aspect_ratings,
        "is_spam": False,
        "is_meaningless": False
    }