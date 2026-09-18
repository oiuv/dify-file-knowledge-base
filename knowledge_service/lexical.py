"""Local BM25 retrieval and rank fusion; no external index or model calls."""

import math
import re
import unicodedata
from collections import Counter, defaultdict

import numpy as np

# Preserve complete identifiers, then add snake_case / camelCase components.
_TOKEN = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002fa1f]+|[A-Za-z0-9]+(?:[_-]+[A-Za-z0-9]+)*"
)
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z]|[0-9]|$)|[A-Z]?[a-z]+|[0-9]+")


def tokenize(text):
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\\([_`*])", r"\1", text)
    tokens = []
    for match in _TOKEN.finditer(text):
        raw = match.group()
        if raw[0].isascii():
            variants = [raw.casefold()]
            for component in re.split(r"[_-]+", raw):
                variants.append(component.casefold())
                variants.extend(part.casefold() for part in _CAMEL.findall(component))
            # Count each variant once per occurrence, preserving real term frequencies.
            tokens.extend(dict.fromkeys(variants))
        else:
            # Dictionary-free CJK unigrams and bigrams handle Chinese/English mixtures.
            tokens.extend(raw)
            tokens.extend(raw[i : i + 2] for i in range(len(raw) - 1))
    return tokens


class _BM25Field:
    def __init__(self, texts, k1, b):
        self.count = len(texts)
        self.k1 = k1
        frequencies = [Counter(tokenize(text)) for text in texts]
        lengths = np.array([sum(counter.values()) for counter in frequencies], dtype=np.float64)
        average = float(lengths.mean()) if self.count else 0.0
        self.length_norm = k1 * (1 - b + b * lengths / (average or 1.0))
        postings = defaultdict(list)
        for index, counter in enumerate(frequencies):
            for term, frequency in counter.items():
                postings[term].append((index, frequency))
        self.postings = {}
        for term, entries in postings.items():
            ids = np.array([index for index, _ in entries], dtype=np.intp)
            tf = np.array([frequency for _, frequency in entries], dtype=np.float64)
            idf = math.log1p((self.count - len(entries) + 0.5) / (len(entries) + 0.5))
            contributions = idf * tf * (k1 + 1) / (tf + self.length_norm[ids])
            self.postings[term] = (ids, contributions)

    def score(self, terms):
        scores = np.zeros(self.count, dtype=np.float64)
        for term in terms:
            posting = self.postings.get(term)
            if posting is not None:
                ids, contributions = posting
                scores[ids] += contributions
        return scores


class BM25Index:
    """Weighted title/body BM25 fields sharing a deterministic tokenizer."""

    def __init__(self, titles, contents, *, k1=1.2, b=0.75, title_weight=2.0):
        if len(titles) != len(contents):
            raise ValueError("BM25 title/content counts differ")
        self.body = _BM25Field(contents, k1, b)
        self.title = _BM25Field(titles, k1, b) if title_weight else None
        self.title_weight = title_weight

    def rank(self, query, eligible, limit):
        terms = set(tokenize(query))
        if not terms or not eligible or limit <= 0:
            return []
        scores = self.body.score(terms)
        if self.title is not None:
            scores += self.title_weight * self.title.score(terms)
        # Never pad lexical recall with zero-match documents. Filtering precedes top-k.
        matching = [index for index in eligible if scores[index] > 0]
        return sorted(matching, key=lambda index: (-scores[index], index))[:limit]


def reciprocal_rank_fusion(rankings, k=60):
    """Fuse unique document IDs; normalize by the theoretical maximum to [0, 1].

    Scores express rank agreement, not semantic similarity or probabilities.
    Empty routes retain their weight: a hit in only one of two routes is <= 0.5.
    """
    if k < 1:
        raise ValueError("RRF_K must be positive")
    if not rankings:
        return []
    scores = defaultdict(float)
    best_ranks = {}
    for ranking in rankings:
        for rank, index in enumerate(dict.fromkeys(ranking), start=1):
            scores[index] += 1.0 / (k + rank)
            best_ranks[index] = min(best_ranks.get(index, rank), rank)
    upper_bound = len(rankings) / (k + 1)
    order = sorted(scores, key=lambda index: (-scores[index], best_ranks[index], index))
    return [(index, min(1.0, scores[index] / upper_bound)) for index in order]
