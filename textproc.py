"""Text cleaning: normalise, tokenise, remove stop words, stem, split sentences."""
import re
import unicodedata

STOPWORDS = frozenset("""
a about above after again against all also am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have having
he her here hers herself him himself his how i if in into is it its itself just me more most my myself no
nor not now of off on once only or other our ours ourselves out over own same she should so some such than
that the their theirs them themselves then there these they this those through to too under until up very
was we were what when where which while who whom why will with would you your yours yourself yourselves
s t don doesn didn isn wasn aren won wouldn couldn shouldn hasn haven hadn ll re ve d m
one two three four many much may might must shall upon within without across along around among
""".split())

_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)*")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def normalise(text: str) -> str:
    """Unicode-normalise, strip accents, unify quotes and lower-case."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    return text.lower()


def words(text: str) -> list:
    """All lower-case words (stop words kept). Possessive 's and apostrophes are dropped."""
    out = []
    for tok in _TOKEN_RE.findall(normalise(text)):
        if tok.endswith("'s"):
            tok = tok[:-2]
        out.append(tok.replace("'", ""))
    return [w for w in out if w]


def stem(word: str) -> str:
    """A tiny suffix stripper so that 'planets' and 'planet' share one dimension."""
    if len(word) <= 4:
        return word
    for suffix, replacement in (("ies", "y"), ("ing", ""), ("ed", ""), ("s", "")):
        if word.endswith(suffix):
            if suffix == "s" and word.endswith(("ss", "us", "is")):
                continue
            candidate = word[: len(word) - len(suffix)] + replacement
            if len(candidate) >= 3:
                return candidate
    return word


def clean_tokens(text: str) -> list:
    """The pipeline used to build term-frequency vectors."""
    return [stem(w) for w in words(text) if w not in STOPWORDS and len(w) > 2]


def split_sentences(text: str, min_words: int = 4) -> list:
    """Split into sentences, dropping fragments shorter than `min_words` words."""
    sentences = []
    for part in _SENT_SPLIT_RE.split(text):
        part = part.strip()
        if part and len(words(part)) >= min_words:
            sentences.append(part)
    return sentences
