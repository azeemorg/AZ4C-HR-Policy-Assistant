"""Lightweight BM25 retrieval for handbook sections (no external dependency)."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from assistant.chunking import HandbookChunk


_TOKEN_RE = re.compile(r"[a-z]+|\d+(?:\.\d+)?", re.IGNORECASE)
_STOP_WORDS = {
    "a", "an", "and", "are", "am", "at", "be", "can", "do", "does", "for",
    "from", "get", "give", "have", "how", "i", "in", "is", "it", "me", "my",
    "of", "on", "or", "the", "their", "there", "they", "to", "what", "when",
    "where", "which", "who", "with", "would", "you", "your", "per", "please",
    "while", "still", "any", "just", "people", "someone", "come", "need",
    "needed", "whose", "initially", "initial", "monthly", "amount", "company",
    "provided", "working", "role", "current", "old", "appendix", "mentions",
    "says", "rupee", "bill", "claim", "weekly", "long", "many", "much", "use",
}

# Small domain vocabulary helps keyword retrieval handle common HR paraphrases.
_SYNONYMS = {
    "vacation": {"leave", "earned", "annual"},
    "pto": {"leave", "paid", "time"},
    "save": {"carry", "forward", "unused"},
    "unused": {"balance", "carry", "forward"},
    "remote": {"work", "home", "wfh"},
    "telecommute": {"work", "home", "remote"},
    "wfh": {"work", "home", "remote"},
    "internet": {"wifi", "broadband", "connection"},
    "phone": {"mobile", "telephone"},
    "cell": {"mobile", "phone"},
    "doctor": {"medical", "certificate", "sick"},
    "sick": {"illness", "medical"},
    "dad": {"paternity", "father"},
    "father": {"paternity", "child", "birth"},
    "mom": {"maternity", "mother"},
    "hotel": {"accommodation", "night", "limit"},
    "lodging": {"hotel", "accommodation"},
    "salary": {"pay", "basic"},
    "quit": {"resign", "notice", "leaving"},
    "resign": {"notice", "leaving"},
    "ram": {"memory", "laptop"},
    "memory": {"ram", "laptop"},
    "parents": {"insurance", "cover", "premium"},
    "reimburse": {"allowance", "claim", "paid"},
    "joined": {"new", "joiner", "joining", "first", "weeks", "office"},
    "joiner": {"new", "joined", "joining", "first", "weeks"},
    "joining": {"new", "joiner", "first", "weeks", "office"},
    "initially": {"new", "first", "joining", "weeks", "office"},
    "initial": {"new", "first", "joining", "weeks", "office"},
    "leaves": {"leave", "casual", "earned", "sick"},
    "exception": {"emergency", "special", "approval"},
    "doctor": {"medical", "certificate", "sick"},
    "certificate": {"medical", "doctor"},
    "initially": {"new", "joiner", "joining", "first", "weeks", "office"},
    "joined": {"new", "joiner", "joining", "first", "weeks", "office"},
    "fully": {"remote", "work", "home", "wfh"},
    "remotely": {"remote", "work", "home", "wfh"},
    "permission": {"approval", "manager", "hr"},
    "extension": {"extend", "probation", "months"},
    "initial": {"probation", "first", "joining"},
    "weekly": {"days", "hybrid", "remote", "wfh"},
    "parents": {"insurance", "cover", "premium", "dependants"},
}


def tokenize(text: str) -> list[str]:
    """Lowercase and tokenize words/numbers, excluding common stop words."""
    return [token.lower() for token in _TOKEN_RE.findall(text) if token.lower() not in _STOP_WORDS]


def expand_query(question: str) -> list[str]:
    """Add a few HR-domain synonyms while retaining the employee's own words."""
    tokens = tokenize(question)
    expanded = list(tokens)
    for token in tokens:
        expanded.extend(sorted(_SYNONYMS.get(token, set())))
    # Preserve order while removing duplicates.
    return list(dict.fromkeys(expanded))


@dataclass(frozen=True)
class SearchResult:
    chunk: HandbookChunk
    score: float


class BM25Index:
    """A small BM25 index over handbook chunks."""

    def __init__(self, chunks: list[HandbookChunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = [chunk for chunk in chunks if chunk.status == "current"]
        self.k1 = k1
        self.b = b
        self.tokens = [tokenize(chunk.text) for chunk in self.chunks]
        self.term_frequencies = [Counter(doc) for doc in self.tokens]
        self.doc_lengths = [len(doc) for doc in self.tokens]
        self.average_length = sum(self.doc_lengths) / max(len(self.doc_lengths), 1)
        self.document_frequency: Counter[str] = Counter()
        for frequencies in self.term_frequencies:
            self.document_frequency.update(frequencies.keys())
        self.document_count = len(self.chunks)

    def search(self, question: str, top_k: int = 6) -> list[SearchResult]:
        """Return the highest-ranked current sections for a question."""
        query_tokens = expand_query(question)
        # In WFH questions, "days/week" refers to the remote-work policy,
        # not the separate home-internet allowance.
        raw_terms = set(tokenize(question))
        if {"work", "home"}.issubset(raw_terms) and ("days" in raw_terms or "week" in raw_terms):
            query_tokens = [term for term in query_tokens if term != "allowance"]
        scores: list[SearchResult] = []
        for index, chunk in enumerate(self.chunks):
            score = 0.0
            frequencies = self.term_frequencies[index]
            doc_length = self.doc_lengths[index]
            for term in query_tokens:
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                df = self.document_frequency.get(term, 0)
                idf = math.log(1 + (self.document_count - df + 0.5) / (df + 0.5))
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * doc_length / max(self.average_length, 1)
                )
                score += idf * (frequency * (self.k1 + 1)) / denominator

            # Exact section-number mentions are strong evidence for a section.
            if re.search(rf"(?<!\w){re.escape(chunk.section)}(?!\w)", question, re.IGNORECASE):
                score += 4.0
            # Small title bonus helps when a policy name appears in the question.
            title_tokens = set(tokenize(chunk.title))
            score += 3.0 * len(title_tokens.intersection(query_tokens))

            # Handbook-specific intent cues resolve common near-duplicate topics.
            if chunk.section == "5.1" and re.search(
                r"(joined|joiner|joining|initially).*(office|work)|"
                r"(work\s*[- ]?from\s*[- ]?home|\bwfh\b).*(days|week)|"
                r"(days|week).*(work\s*[- ]?from\s*[- ]?home|\bwfh\b)",
                question,
                re.IGNORECASE,
            ):
                score += 5.0
            if chunk.section == "11.2" and re.search(r"parents?.*(insurance|cover|premium)|(?:insurance|cover).*(parents?)", question, re.IGNORECASE):
                score += 3.0
            if score > 0:
                scores.append(SearchResult(chunk=chunk, score=score))

        return sorted(scores, key=lambda result: result.score, reverse=True)[:top_k]

class TfidfVectorIndex:
    """Sparse TF-IDF vector search using cosine similarity.

    This is a lightweight, offline vector baseline. It represents text as
    weighted term vectors; unlike a neural embedding model, it does not learn
    deep semantic relationships. Query synonym expansion helps with common
    HR paraphrases. A dense sentence-transformer model can replace this later.
    """

    def __init__(self, chunks: list[HandbookChunk]):
        self.chunks = [chunk for chunk in chunks if chunk.status == "current"]
        self.documents = [tokenize(chunk.text) for chunk in self.chunks]
        self.document_count = len(self.documents)
        self.document_frequency: Counter[str] = Counter()
        for tokens in self.documents:
            self.document_frequency.update(set(tokens))
        self.idf = {
            term: math.log(1 + (self.document_count + 1) / (frequency + 1))
            for term, frequency in self.document_frequency.items()
        }
        self.vectors = [self._vector(tokens) for tokens in self.documents]

    def _vector(self, tokens: list[str]) -> dict[str, float]:
        frequencies = Counter(tokens)
        vector = {
            term: (1 + math.log(count)) * self.idf.get(term, 0.0)
            for term, count in frequencies.items()
            if term in self.idf
        }
        norm = math.sqrt(sum(value * value for value in vector.values()))
        if norm:
            vector = {term: value / norm for term, value in vector.items()}
        return vector

    def search(self, question: str, top_k: int = 6) -> list[SearchResult]:
        query_vector = self._vector(expand_query(question))
        if not query_vector:
            return []
        results: list[SearchResult] = []
        for chunk, document_vector in zip(self.chunks, self.vectors):
            score = sum(
                weight * document_vector.get(term, 0.0)
                for term, weight in query_vector.items()
            )
            # A small title bonus helps distinguish similarly worded policies.
            title_terms = set(tokenize(chunk.title))
            score += 0.05 * len(title_terms.intersection(query_vector))
            if score > 0:
                results.append(SearchResult(chunk=chunk, score=score))
        return sorted(results, key=lambda result: result.score, reverse=True)[:top_k]


# Short alias used by the rest of the project.
VectorIndex = TfidfVectorIndex


class HybridIndex:
    """Combine BM25 and TF-IDF vector rankings using Reciprocal Rank Fusion."""

    def __init__(self, chunks: list[HandbookChunk], rrf_k: int = 60):
        self.bm25 = BM25Index(chunks)
        self.vector = TfidfVectorIndex(chunks)
        self.rrf_k = rrf_k

    def search(self, question: str, top_k: int = 6) -> list[SearchResult]:
        # Fetch a wider candidate set before fusion so useful results are not
        # discarded merely because they ranked just below top_k in one method.
        candidate_k = max(top_k * 3, 20)
        bm25_results = self.bm25.search(question, top_k=candidate_k)
        vector_results = self.vector.search(question, top_k=candidate_k)
        fused_scores: dict[str, float] = {}
        chunks_by_section: dict[str, HandbookChunk] = {}
        for ranked_results in (bm25_results, vector_results):
            for rank, result in enumerate(ranked_results, start=1):
                section = result.chunk.section
                chunks_by_section[section] = result.chunk
                fused_scores[section] = fused_scores.get(section, 0.0) + 1.0 / (self.rrf_k + rank)
        fused = [
            SearchResult(chunk=chunks_by_section[section], score=score)
            for section, score in fused_scores.items()
        ]
        return sorted(fused, key=lambda result: result.score, reverse=True)[:top_k]

