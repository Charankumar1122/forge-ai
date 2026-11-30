"""BM25 retrieval + a deterministic query-coverage score.

No embedding model is needed: BM25 over stemmed tokens is strong on policy/catalogue text and
fully deterministic, which keeps the optimizer's retrieval diagnostics trustworthy.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from .docs import Chunk

STOP = set("""a an the and or but if then else of to in on at by for with from as is are was were be been being
this that these those it its i me my we our you your they their he she him her do does did done have has had can could
should would will shall may might must not no yes what which who whom whose when where why how about into over under
than too very so just also any all each every some such there here per via us up out off again""".split())


def stem(w: str) -> str:
    if w == "paid":
        return "pay"

    for suf in ("ingly", "edly", "ing", "ed", "es", "ly", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]

    return w


def tokenize(text: str, keep_stop: bool = False) -> list[str]:
    toks = re.findall(r"[a-z0-9]+(?:[.'-][a-z0-9]+)*", text.lower())
    return [stem(t) for t in toks if keep_stop or t not in STOP]


class Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.4, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(c.text)) for c in chunks]
        self.len = [sum(t.values()) or 1 for t in self.tf]
        self.avg = sum(self.len) / max(1, len(self.len))
        df: dict[str, int] = defaultdict(int)
        for t in self.tf:
            for w in t:
                df[w] += 1
        n = len(chunks)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, ln in zip(self.tf, self.len):
            s = 0.0
            for w in q:
                f = tf.get(w, 0)
                if f:
                    s += self.idf.get(w, 0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * ln / self.avg))
            out.append(s)
        return out

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        sc = self.scores(query)
        order = sorted(range(len(sc)), key=lambda i: -sc[i])[:k]
        return [(self.chunks[i], sc[i]) for i in order if sc[i] > 0]

    def rank_of(self, query: str, chunk_id: str) -> int | None:
        sc = self.scores(query)
        order = sorted(range(len(sc)), key=lambda i: -sc[i])
        for r, i in enumerate(order, 1):
            if self.chunks[i].id == chunk_id:
                return r if sc[i] > 0 else None
        return None

    def best_chunk_coverage(self, query: str) -> float:
        """Like `coverage`, but all the terms must co-occur in ONE chunk (stricter: scattered words don't count)."""
        q = set(tokenize(query))
        if not q:
            return 0.0
        max_idf = max(self.idf.values()) if self.idf else 1.0
        wts = {w: self.idf.get(w, max_idf) for w in q}
        tot = sum(wts.values())
        best = 0.0
        for tf in self.tf:
            got = sum(wt for w, wt in wts.items() if w in tf)
            best = max(best, got / tot)
        return best

    def coverage(self, query: str, k: int = 4) -> float:
        """IDF-weighted share of the query's content terms that appear in the top-k chunks.
        ~1.0 = the corpus talks about everything asked; ~0.0 = the corpus never mentions it.
        Terms unseen anywhere in the corpus count as maximally informative-and-missing."""
        q = set(tokenize(query))
        if not q:
            return 0.0
        top = self.search(query, k)
        seen: set[str] = set()
        for c, _ in top:
            seen |= set(tokenize(c.text))
        max_idf = max(self.idf.values()) if self.idf else 1.0
        tot = got = 0.0
        for w in q:
            wt = self.idf.get(w, max_idf)
            tot += wt
            if w in seen:
                got += wt
        return got / tot if tot else 0.0
