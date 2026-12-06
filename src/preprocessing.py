import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download("stopwords", quiet=True)

STOPWORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()


def preprocess_text(text: str) -> list[str]:
    if not text:
        return []
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [
        STEMMER.stem(token)
        for token in tokens
        if token not in STOPWORDS and len(token) > 1
    ]