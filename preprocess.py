"""Text preprocessing shared by the notebook and Streamlit app."""
import re
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Keep negation words because they can reverse the meaning of a movie plot.
_NEGATIONS = {"no", "nor", "not", "never", "none", "cannot"}
_STOP_WORDS = set(ENGLISH_STOP_WORDS) - _NEGATIONS
_STEMMER = PorterStemmer()


def clean_text(text):
    """Lowercase, tokenize, remove noise/stop words, and Porter-stem tokens."""
    tokens = re.findall(r"[a-z]+", str(text).lower())
    tokens = [
        _STEMMER.stem(token)
        for token in tokens
        if token not in _STOP_WORDS and len(token) > 1
    ]
    return " ".join(tokens)
