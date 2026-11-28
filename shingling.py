"""Hashing-based shingling used to find shared sentences between two documents.

A *shingle* is a run of k consecutive words. Each shingle is reduced to a 64-bit
polynomial rolling hash, so two sentences can be compared through integer sets
(Jaccard similarity) instead of comparing strings character by character.
"""
from .textproc import clean_tokens, split_sentences, words
from .vectors import cosine_similarity

MASK = (1 << 64) - 1
BASE = 1_000_003
_FNV_OFFSET = 0xCBF29CE484222325
_FNV_PRIME = 0x100000001B3


def hash_word(word: str) -> int:
    """64-bit FNV-1a hash of one word."""
    h = _FNV_OFFSET
    for byte in word.encode("utf-8"):
        h ^= byte
        h = (h * _FNV_PRIME) & MASK
    return h


def shingle_hashes(tokens: list, k: int = 3) -> set:
    """Rolling hash of every k-word window: H = sum w_i * BASE^(k-1-i)  (mod 2^64)."""
    n = len(tokens)
    if n == 0:
        return set()
    k = min(k, n)
    hw = [hash_word(t) for t in tokens]
    top = pow(BASE, k - 1, 1 << 64)
    h = 0
    for i in range(k):
        h = (h * BASE + hw[i]) & MASK
    out = {h}
    for i in range(k, n):
        h = ((h - hw[i - k] * top) * BASE + hw[i]) & MASK   # slide the window by one word
        out.add(h)
    return out


def _bag(sentence: str) -> dict:
    bag = {}
    for tok in clean_tokens(sentence):
        bag[tok] = bag.get(tok, 0) + 1
    return bag


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def shared_sentences(text_a: str, text_b: str, k: int = 3, near: float = 0.5, para: float = 0.4) -> dict:
    """Find sentences of A that also appear in B.

    1. exact / near copies: word 3-shingle hashes + Jaccard >= `near`. An inverted index
       {shingle_hash: [sentence ids in B]} limits comparisons to sentences sharing a shingle.
    2. paraphrases: for sentences not matched above, the cosine similarity of their
       bag-of-words vectors (same maths as the document comparison) >= `para`.
    """
    sents_a, sents_b = split_sentences(text_a), split_sentences(text_b)
    toks_a = [words(s) for s in sents_a]
    toks_b = [words(s) for s in sents_b]
    sh_a = [shingle_hashes(t, k) for t in toks_a]
    sh_b = [shingle_hashes(t, k) for t in toks_b]

    bags_a = [_bag(x) for x in sents_a]
    bags_b = [_bag(x) for x in sents_b]

    index = {}
    for j, hashes in enumerate(sh_b):
        for h in hashes:
            index.setdefault(h, []).append(j)

    matches = []
    for i, hashes in enumerate(sh_a):
        candidates = {j for h in hashes for j in index.get(h, ())}
        best_j, best = -1, 0.0
        for j in sorted(candidates):
            score = jaccard(hashes, sh_b[j])
            if score > best:
                best_j, best = j, score
        if best_j >= 0 and best >= near:
            matches.append({
                "a": sents_a[i], "b": sents_b[best_j],
                "similarity": round(best, 3),
                "kind": "exact" if toks_a[i] == toks_b[best_j] else "near",
            })
        elif len(sents_a) * len(sents_b) <= 40_000:
            bag_j, bag_best = -1, 0.0
            for j in range(len(sents_b)):
                c = cosine_similarity(bags_a[i], bags_b[j])
                if c > bag_best:
                    bag_j, bag_best = j, c
            if bag_j >= 0 and bag_best >= para:
                matches.append({"a": sents_a[i], "b": sents_b[bag_j],
                                "similarity": round(bag_best, 3), "kind": "paraphrase"})
    return {
        "matches": matches,
        "sentences_a": len(sents_a),
        "sentences_b": len(sents_b),
        "coverage_a": round(len(matches) / len(sents_a), 3) if sents_a else 0.0,
        "coverage_b": round(len({m["b"] for m in matches}) / len(sents_b), 3) if sents_b else 0.0,
    }
