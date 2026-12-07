"""Shared text utilities for the TechPulse AI project.

The module holds the HTML cleaning, the contraction handling, the NLP
preprocessing pipeline and the handcrafted style features in one place, so that
the notebook used for training and the Streamlit application used at inference
time apply exactly the same transformations.
"""

import re

import nltk
import numpy as np
from nltk import pos_tag
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer

# NLTK_BOOTSTRAP: the corpora this module needs. Streamlit Community Cloud
# installs the nltk package but not its data, so any resource that is missing is
# fetched once at import time. Locally the data is normally already present and
# the download is skipped.
for _resource_path, _resource_name in [
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
        ("corpora/stopwords", "stopwords"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger")]:
    try:
        nltk.data.find(_resource_path)
    except LookupError:
        nltk.download(_resource_name, quiet=True)

LABELS = ["Negative", "Neutral", "Positive"]

# ---------------------------------------------------------------------------
# Contractions
# ---------------------------------------------------------------------------
# Negated contractions are expanded first and in their own pass, so that "isn't"
# becomes "is not" and not "is not" plus a leftover "t".
NEGATED_CONTRACTIONS = {
    "can't": "can not",
    "cannot": "can not",
    "won't": "will not",
    "shan't": "shall not",
    "ain't": "is not",
    "n't": " not",
}

OTHER_CONTRACTIONS = {
    "'re": " are",
    "'ve": " have",
    "'ll": " will",
    "'m": " am",
    "'d": " would",
    "'s": " is",
}

# Words that must survive stopword removal even though several of them are two
# characters long or appear on the NLTK stopword list. Removing them flips the
# polarity of the sentence ("not good" would become "good").
NEGATION_WORDS = {
    "not", "no", "never", "nor", "none", "nothing", "nobody", "nowhere",
    "neither", "without", "hardly", "barely", "scarcely", "cannot",
    "isnt", "arent", "wasnt", "werent", "dont", "doesnt", "didnt", "wont",
    "wouldnt", "cant", "couldnt", "shouldnt", "mightnt", "mustnt", "neednt",
}

# Contrast markers are kept because they usually introduce the clause that
# carries the final verdict of a review ("great screen but the battery dies").
CONTRAST_WORDS = {"but", "however", "although", "though", "yet"}

PENN_TO_WORDNET = {"n": wordnet.NOUN, "v": wordnet.VERB,
                   "j": wordnet.ADJ, "r": wordnet.ADV}

# Lemmas of auxiliary verbs that appear once the text has been lemmatised, plus
# a few discourse fillers. They carry no sentiment and only add noise.
EXTRA_STOPWORDS = {
    "be", "been", "being", "ha", "wa", "doe", "did", "do", "have", "has",
    "had", "also", "would", "will", "could", "should", "may", "might",
    "must", "can", "upon", "via", "im", "ive", "id", "us", "get", "got",
}

_LEMMATIZER = WordNetLemmatizer()
_STOPWORDS = None


def _stopword_set():
    """Load the NLTK stopword list once and keep it in memory."""
    global _STOPWORDS
    if _STOPWORDS is None:
        try:
            _STOPWORDS = set(stopwords.words("english"))
        except LookupError:  # the notebook downloads the corpora before use
            nltk.download("stopwords", quiet=True)
            _STOPWORDS = set(stopwords.words("english"))
    return _STOPWORDS


def clean_html_tags(raw_html):
    """Remove HTML tags and the escaped entities that Hacker News returns."""
    if not isinstance(raw_html, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", raw_html)
    text = text.replace("&quot;", '"').replace("&#x27;", "'").replace("&#x2F;", "/")
    text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    return re.sub(r"\s+", " ", text).strip()


def expand_contractions(text):
    """Expand English contractions before any punctuation is removed.

    The negated forms run first, so the apostrophe is still available when they
    are matched. The trailing "t" of forms such as "doesn't" is handled by the
    "n't" rule itself.
    """
    for pattern, replacement in NEGATED_CONTRACTIONS.items():
        text = text.replace(pattern, replacement)
    for pattern, replacement in OTHER_CONTRACTIONS.items():
        text = text.replace(pattern, replacement)
    return text


def tokenize(text):
    """Lowercase, strip URLs, punctuation and digits, and expand contractions."""
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = expand_contractions(text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return text.split()


def filter_tokens(lemmas):
    """Remove stopwords while keeping negation and contrast markers."""
    kept = []
    for token in lemmas:
        if token in NEGATION_WORDS or token in CONTRAST_WORDS:
            kept.append(token)
        elif token in _stopword_set() or token in EXTRA_STOPWORDS or len(token) < 2:
            continue
        else:
            kept.append(token)
    return kept


def lemmatize_tokens(tokens):
    """Lemmatise each token with the part of speech it has in the sentence.

    Without the part of speech WordNet assumes a noun, which turns the verb
    "dies" into "dy". Tagging first and passing the matching WordNet category
    gives "die" instead.
    """
    if not tokens:
        return []
    try:
        tagged = pos_tag(tokens)
    except LookupError:
        nltk.download("averaged_perceptron_tagger_eng", quiet=True)
        nltk.download("averaged_perceptron_tagger", quiet=True)
        tagged = pos_tag(tokens)

    lemmas = []
    for word, tag in tagged:
        wn_pos = PENN_TO_WORDNET.get(tag[0].lower(), wordnet.NOUN)
        lemmas.append(_LEMMATIZER.lemmatize(word, wn_pos))
    return lemmas


def preprocess_text(text):
    """Full preprocessing pipeline used by the models and the application.

    The order matters: the part-of-speech tagger sees the complete sentence,
    including the function words that are dropped afterwards, because the tag
    of a word depends on its context.
    """
    tokens = tokenize(clean_html_tags(text))
    lemmas = lemmatize_tokens(tokens)
    return " ".join(filter_tokens(lemmas))


def handcrafted_features(texts):
    """Style features that are independent of the vocabulary.

    The VADER compound score is deliberately not part of this block: it defines
    the training labels, so using it as a feature would leak the target.
    """
    rows = []
    for text in texts:
        text = str(text)
        words = text.split()
        n_words = max(len(words), 1)
        letters = [c for c in text if c.isalpha()]
        upper = sum(1 for c in letters if c.isupper())
        rows.append([
            np.log1p(len(words)),
            text.count("!"),
            text.count("?"),
            upper / max(len(letters), 1),
            sum(1 for w in words if w.lower() in NEGATION_WORDS),
            np.mean([len(w) for w in words]) if words else 0.0,
            sum(1 for w in words if w.isupper() and len(w) > 1),
        ])
    return np.asarray(rows, dtype=float)


HANDCRAFTED_NAMES = ["log_word_count", "exclamation_marks", "question_marks",
                     "uppercase_ratio", "negation_count", "mean_word_length",
                     "all_caps_words"]
