"""
Google Perspective API — toxicity / spam screening for reviews.

Set in backend/.env:
  PERSPECTIVE_API_KEY=your_google_cloud_api_key

Enable the Perspective Comment Analyzer API in Google Cloud Console.
Request access: https://developers.perspectiveapi.com/s/
"""

import os

import requests
from dotenv import load_dotenv

load_dotenv()

PERSPECTIVE_URL = "https://commentanalyzer.googleapis.com/v1alpha1/comments:analyze"

# Attribute thresholds (0–1 probability scores returned by the API)
THRESHOLDS = {
    "TOXICITY": 0.72,
    "SEVERE_TOXICITY": 0.60,
    "INSULT": 0.72,
    "PROFANITY": 0.72,
    "THREAT": 0.65,
    "IDENTITY_ATTACK": 0.72,
    "OBSCENE": 0.72,
    "SPAM": 0.75,
}

REQUESTED_ATTRIBUTES = {name: {} for name in THRESHOLDS}

ABUSIVE_LABELS = {
    "TOXICITY": "toxic language",
    "SEVERE_TOXICITY": "severely toxic language",
    "INSULT": "insulting language",
    "PROFANITY": "profanity",
    "THREAT": "threatening language",
    "IDENTITY_ATTACK": "identity-based attacks",
    "OBSCENE": "obscene language",
}


def _summary_score(payload: dict, attribute: str) -> float:
    try:
        return float(
            payload["attributeScores"][attribute]["summaryScore"]["value"]
        )
    except (KeyError, TypeError, ValueError):
        return 0.0


def check_perspective(text: str) -> dict:
    """
    Returns:
      { "blocked": False } — allow review
      { "blocked": True, "reason": "abusive"|"spam", "message": "..." }
      { "blocked": False, "skipped": True } — no API key or API unavailable
    """
    api_key = os.getenv("PERSPECTIVE_API_KEY")
    if not api_key:
        return {"blocked": False, "skipped": True}

    params = {"key": api_key}
    body = {
        "comment": {"text": text},
        "requestedAttributes": REQUESTED_ATTRIBUTES,
        "doNotStore": True,
    }

    try:
        resp = requests.post(PERSPECTIVE_URL, params=params, json=body, timeout=10)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException:
        return {"blocked": False, "skipped": True, "error": "perspective_request_failed"}

    scores = {attr: _summary_score(data, attr) for attr in THRESHOLDS}

    spam_score = scores.get("SPAM", 0.0)
    if spam_score >= THRESHOLDS["SPAM"]:
        return {
            "blocked": True,
            "reason": "spam",
            "message": "⚠️ Your review looks like spam or random text. Please write a real review.",
            "scores": scores,
        }

    for attr, label in ABUSIVE_LABELS.items():
        threshold = THRESHOLDS.get(attr, 1.0)
        if scores.get(attr, 0.0) >= threshold:
            return {
                "blocked": True,
                "reason": "abusive",
                "message": (
                    f"⚠️ Your review was flagged for {label}. "
                    "Please keep feedback respectful."
                ),
                "scores": scores,
                "triggered": attr,
            }

    return {"blocked": False, "scores": scores}
