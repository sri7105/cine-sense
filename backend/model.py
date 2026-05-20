import re
import unicodedata

import numpy as np
from transformers import pipeline

from perspective_check import check_perspective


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


_COMMON_BIGRAMS = frozenset({
    "th", "he", "in", "er", "an", "re", "on", "at", "en", "nd", "ti", "es", "or",
    "te", "of", "ed", "is", "it", "al", "ar", "st", "to", "nt", "ng", "se", "ha",
    "as", "ou", "io", "le", "ve", "co", "me", "de", "hi", "ri", "ro", "ic", "ne",
    "ea", "ra", "ce", "li", "ch", "ll", "be", "ma", "si", "om", "ur", "ca", "fo",
})


def _english_bigram_ratio(word: str) -> float:
    w = re.sub(r"[^a-zA-Z]", "", word).lower()
    if len(w) < 4:
        return 1.0
    bigrams = [w[i : i + 2] for i in range(len(w) - 1)]
    if not bigrams:
        return 1.0
    hits = sum(1 for b in bigrams if b in _COMMON_BIGRAMS)
    return hits / len(bigrams)


_VOWELS_RE = re.compile(r"[aeiouy]", re.I)
_CONSONANT_RUN_RE = re.compile(r"[bcdfghjklmnpqrstvwxyz]{4,}", re.I)
_VOWEL_RUN_RE = re.compile(r"[aeiouy]{4,}", re.I)
_KEYBOARD_ROW_RE = re.compile(
    r"[asdfghjkl]{8,}|[qwertyuiop]{8,}|[zxcvbnm]{8,}", re.I
)


def _clean_latin_word(word: str) -> str:
    return re.sub(r"[^a-zA-Z]", "", word).lower()


def _is_gibberish_latin_word(word: str) -> bool:
    """Detect keyboard mash using letter patterns only (no word lists)."""
    w = _clean_latin_word(word)
    if len(w) < 5:
        return False

    if _CONSONANT_RUN_RE.search(w) or _VOWEL_RUN_RE.search(w):
        return True

    vowel_count = len(_VOWELS_RE.findall(w))
    vowel_ratio = vowel_count / len(w)
    if vowel_ratio < 0.12 or vowel_ratio > 0.88:
        return True

    bigram_ratio = _english_bigram_ratio(w)
    if len(w) >= 6 and bigram_ratio < 0.38:
        return True
    if len(w) >= 10 and bigram_ratio < 0.45:
        return True

    return False


def _latin_review_is_gibberish(text: str) -> bool:
    """True when Latin-heavy review text is mostly nonsense."""
    words = re.findall(r"[a-zA-Z']+", text)
    substantial = [w for w in words if len(_clean_latin_word(w)) >= 4]
    if not substantial:
        return False

    flags = [_is_gibberish_latin_word(w) for w in substantial]
    gibberish_count = sum(flags)

    if any(len(_clean_latin_word(w)) >= 8 and flag for w, flag in zip(substantial, flags)):
        return True

    if gibberish_count / len(substantial) >= 0.5:
        return True

    if flags and gibberish_count >= 1:
        latin_len = sum(1 for c in text if _is_latin_letter(c))
        if latin_len >= 10:
            others = [_clean_latin_word(w) for w, flag in zip(substantial, flags) if not flag]
            if not others or all(len(w) <= 3 for w in others):
                return True

    return False


_WEBSITE_RE = re.compile(
    r"(?i)(?:"
    r"https?://|ftp://|"
    r"www\.|"
    r"\b[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.(?:"
    r"com|org|net|edu|gov|mil|int|"
    r"io|co|in|uk|de|fr|au|ca|nz|"
    r"info|biz|me|tv|app|dev|xyz|site|online|store|blog|tech|cloud|ai|ly|cc|tk"
    r")(?:/[^\s]*)?"
    r")"
)


def contains_website(text: str) -> bool:
    """True if the review includes a URL or domain (links not allowed)."""
    return bool(_WEBSITE_RE.search((text or "").strip()))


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
    """Detects gibberish or empty reviews (pattern-based; no word lists)."""
    text = text.strip()
    letters = _unicode_letters(text)

    if len(letters) < 1:
        return True, "A review must contain letters or words."
    if len(letters) < 3:
        return True, "Your review is too short to be meaningful."

    if re.search(r"(.)\1{4,}", text):
        return True, "Your review contains too many repeated characters."

    if _is_mostly_latin(text):
        latin = "".join(c for c in letters if _is_latin_letter(c))
        lower = latin.lower()

        if _KEYBOARD_ROW_RE.search(lower):
            return True, "Please provide a review with actual words."

        if len(latin) > 4:
            vowel_ratio = len(_VOWELS_RE.findall(lower)) / len(latin)
            if vowel_ratio < 0.05 or vowel_ratio > 0.9:
                return True, "The text seems to be gibberish. Please write a proper review."

        if _latin_review_is_gibberish(text):
            return True, "Please provide a review with actual words."

    return False, None


def _perspective_block_result(review: str):
    """Google Perspective API — spam / toxic (does not touch sentiment model)."""
    perspective = check_perspective(review)
    if not perspective.get("blocked"):
        return None

    if perspective.get("reason") == "spam":
        return {
            "rating": 0,
            "sentiment": "meaningless",
            "aspects": {},
            "is_spam": False,
            "is_meaningless": True,
            "message": perspective.get("message"),
        }

    return {
        "rating": 0,
        "sentiment": "abusive",
        "aspects": {},
        "is_spam": False,
        "is_meaningless": False,
        "is_abusive": True,
        "message": perspective.get("message"),
    }


def analyze(review):
    if contains_website(review):
        return {
            "rating": 0,
            "sentiment": "invalid",
            "aspects": {},
            "is_spam": False,
            "is_meaningless": False,
            "has_url": True,
            "message": "⚠️ Links and websites are not allowed in reviews.",
        }

    meaningless, msg = is_meaningless(review)
    if meaningless:
        return {
            "rating": 0,
            "sentiment": "meaningless",
            "aspects": {},
            "is_spam": False,
            "is_meaningless": True,
            "message": f"⚠️ {msg}",
        }

    blocked = _perspective_block_result(review)
    if blocked:
        return blocked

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