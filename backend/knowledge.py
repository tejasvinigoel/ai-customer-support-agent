"""Small RAG knowledge base: markdown split by `##` headings, ranked with BM25 (pure Python, no API needed).

Retrieval is deliberately separate from generation so it can be evaluated on its own (see evaluate.py).
An embedding retriever can replace `search()` without touching the agent.
"""
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_STOP = frozenset("a an and are as at be but by can do does for from has have how i if in is it its me my of on or "
                  "so that the their them then there they this to was were what when where which who why will with "
                  "you your".split())


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def tokenize(text: str) -> list[str]:
    return [_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP]


@dataclass(frozen=True)
class Chunk:
    title: str
    text: str


class KnowledgeBase:
    K1, B = 1.5, 0.75

    def __init__(self, path: str):
        self.chunks = self._load(Path(path).read_text())
        # Titles are repeated so a heading match outweighs an incidental body match.
        self._docs = [Counter(tokenize(f"{c.title} {c.title} {c.text}")) for c in self.chunks]
        self._lens = [sum(d.values()) for d in self._docs]
        self._avg = sum(self._lens) / max(len(self._lens), 1)
        df = Counter(term for d in self._docs for term in d)
        n = len(self._docs)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    @staticmethod
    def _load(markdown: str) -> list[Chunk]:
        parts = re.split(r"^## +", markdown, flags=re.MULTILINE)[1:]
        chunks = []
        for part in parts:
            title, _, body = part.partition("\n")
            chunks.append(Chunk(title.strip(), body.strip()))
        return chunks

    def search(self, query: str, k: int = 3, min_score: float = 0.5) -> list[dict]:
        terms = tokenize(query)
        scored = []
        for i, doc in enumerate(self._docs):
            score = 0.0
            for t in terms:
                tf = doc.get(t, 0)
                if tf:
                    norm = tf * (self.K1 + 1) / (tf + self.K1 * (1 - self.B + self.B * self._lens[i] / self._avg))
                    score += self._idf[t] * norm
            if score >= min_score:
                scored.append((score, i))
        scored.sort(reverse=True)
        return [{"title": self.chunks[i].title, "text": self.chunks[i].text, "score": round(s, 2)}
                for s, i in scored[:k]]
