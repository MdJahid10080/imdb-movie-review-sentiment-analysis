"""Transparent lexical support for short-review sentiment and profanity detection."""
import re
from html import unescape

NEGATIVE = {
    "hate": -3.0, "hates": -3.0, "hated": -3.0,
    "awful": -3.0, "horrible": -3.0, "terrible": -3.0,
    "disgusting": -3.0, "worst": -3.0, "garbage": -3.0,
    "trash": -2.5, "sucks": -2.5, "sucked": -2.5,
    "boring": -2.0, "disappointing": -2.0, "disappointed": -2.0,
    "pathetic": -2.5, "worthless": -2.5, "atrocious": -3.0,
    "bad": -1.8, "poor": -1.8, "dislike": -2.0, "dislikes": -2.0, "disliked": -2.0, "stupid": -2.0, "idiot": -2.0,
    "annoying": -1.5, "weak": -1.2, "waste": -2.0,
    "crap": -2.0, "shit": -3.0, "fuck": -3.0,
}
POSITIVE = {
    "love": 3.0, "loved": 3.0, "excellent": 3.0, "amazing": 3.0,
    "fantastic": 3.0, "wonderful": 3.0, "brilliant": 2.5,
    "outstanding": 3.0, "masterpiece": 3.0, "perfect": 3.0,
    "great": 2.2, "good": 1.8, "like": 1.5, "likes": 1.5, "liked": 1.5, "enjoyable": 2.0, "fun": 1.5,
    "beautiful": 1.5, "recommend": 1.8, "best": 2.0,
}
NEGATORS = {"not", "no", "never", "neither", "hardly", "rarely"}
ABUSIVE_TERMS = {
    "fuck", "fucks", "fucked", "fucking", "shit", "shits", "shitty",
    "bullshit", "bitch", "bitches", "bastard", "bastards", "asshole",
    "assholes", "dick", "dicks", "dumbass", "dumbasses", "motherfucker",
    "motherfuckers", "cunt", "idiot", "idiots", "moron", "morons",
    "retard", "retarded",
}


def _tokens(text):
    text = unescape(str(text)).lower()
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"\bain't\b", "is not", text)
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"\b(don|doesn|didn|isn|aren|wasn|weren|haven|hasn|hadn|couldn|wouldn|shouldn|mustn) t\b", r"\1 not", text)
    return re.findall(r"[a-z]+", text)


def detect_abusive_language(text):
    """Return distinct profanity/insult terms; this is not a sentiment label."""
    found = []
    for token in _tokens(text):
        if token in ABUSIVE_TERMS and token not in found:
            found.append(token)
    return found


def rule_based_sentiment(text):
    """Return a strong lexical sentiment decision, or None when ambiguous."""
    words = _tokens(text)
    if not words:
        return None

    score = 0.0
    negate_for = 0
    for word in words:
        if word in NEGATORS:
            negate_for = 3
            continue
        value = NEGATIVE.get(word, POSITIVE.get(word, 0.0))
        if value:
            score += -value if negate_for > 0 else value
            if negate_for > 0:
                negate_for = 0
        elif negate_for > 0:
            negate_for -= 1

    threshold = 1.0 if len(words) <= 5 else 2.0
    if score <= -threshold:
        return "Negative"
    if score >= threshold:
        return "Positive"
    return None
