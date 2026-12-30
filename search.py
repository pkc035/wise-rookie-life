"""법령과 매뉴얼에서 질문과 관련 있는 조문과 쪽을 찾는다.

MeaningSearch: 뜻이 비슷한 글을 찾는다. 앱에서 쓸 검색.
WordSearch: 같은 낱말이 많은 글을 찾는다(BM25). 비교 기준.
"""

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
CACHE = ROOT / "data" / "vectors.npz"
K1, B = 1.5, 0.75


@dataclass(frozen=True)
class Passage:
    source: str  # 근로기준법
    section: str  # 제60조, 42쪽
    title: str  # 연차 유급휴가. 매뉴얼은 빈칸
    text: str
    version: str  # 시행일: 2026-12-10
    url: str

    @property
    def cite(self) -> str:
        return f"{self.source} {self.section}" + (f"({self.title})" if self.title else "")


def load(root: Path = ROOT) -> list[Passage]:
    out = []
    for path in sorted([*(root / "laws").glob("*.md"), *(root / "manual").glob("*.md")]):
        head, *parts = path.read_text().split("\n## ")
        source = head.split("\n")[0].removeprefix("# ")
        version = re.search(r"^(?:시행일|발행): .+$", head, re.M)[0]
        url = re.search(r"^원문: (.+)$", head, re.M)[1]
        for part in parts:
            name, text = part.split("\n", 1)
            m = re.match(r"(제\d+조(?:의\d+)?|\d+쪽)(?:\((.*)\))?$", name)
            out.append(Passage(source, m[1], m[2] or "", text.strip(), version, url))
    return out


def grams(text: str) -> list[str]:
    """한국어는 조사가 붙어 낱말이 그대로 겹치지 않으므로 두 글자씩 자른다."""
    out = []
    for word in re.findall(r"[가-힣]+|[a-z]+|\d+", text.lower()):
        out += [word] if len(word) < 3 or not "가" <= word[0] <= "힣" else [word[i:i + 2] for i in range(len(word) - 1)]
    return out


class WordSearch:
    def __init__(self, passages: list[Passage]):
        self.passages = passages
        self.counts = [Counter(grams(f"{p.source} {p.title} {p.title} {p.text}")) for p in passages]
        self.sizes = [c.total() for c in self.counts]
        self.mean = sum(self.sizes) / len(self.sizes)
        seen = Counter(g for c in self.counts for g in c)
        self.idf = {g: math.log(1 + (len(passages) - n + 0.5) / (n + 0.5)) for g, n in seen.items()}

    def find(self, question: str, k: int = 5) -> list[tuple[Passage, float]]:
        """점수가 높은 순서로 최대 k개. 겹치는 말이 없으면 빈 목록."""
        wanted = [g for g in set(grams(question)) if g in self.idf]
        scored = []
        for p, count, size in zip(self.passages, self.counts, self.sizes, strict=True):
            norm = K1 * (1 - B + B * size / self.mean)
            score = sum(self.idf[g] * count[g] * (K1 + 1) / (count[g] + norm) for g in wanted if count[g])
            if score > 0:
                scored.append((p, score))
        return sorted(scored, key=lambda x: -x[1])[:k]


class MeaningSearch:
    def __init__(self, passages: list[Passage], vectors: np.ndarray, embed):
        self.passages, self.vectors, self.embed = passages, vectors, embed

    @classmethod
    async def build(cls, passages: list[Passage], embed, model: str, cache: Path = CACHE):
        """처음 한 번만 오래 걸린다. 자료나 모델이 바뀌면 다시 만든다."""
        texts = [f"{p.cite}\n{p.text}" for p in passages]
        key = hashlib.sha256("\0".join([model, *texts]).encode()).hexdigest()
        if cache.exists():
            with np.load(cache) as saved:
                if str(saved["key"]) == key:
                    return cls(passages, saved["vectors"], embed)
        vectors = unit(await embed(texts))
        cache.parent.mkdir(exist_ok=True)
        part = cache.with_suffix(".part.npz")  # 저장하다 멈춰도 깨진 파일이 남지 않게
        np.savez(part, key=key, vectors=vectors)
        part.replace(cache)
        return cls(passages, vectors, embed)

    async def find(self, question: str, k: int = 5) -> list[tuple[Passage, float]]:
        """뜻이 가까운 순서로 k개. 관련이 없어도 항상 k개를 준다."""
        scores = self.vectors @ unit(await self.embed([question]))[0]
        return [(self.passages[i], float(scores[i])) for i in np.argsort(-scores)[:k]]


def unit(vectors) -> np.ndarray:
    a = np.array(vectors, dtype=np.float32)
    return a / np.linalg.norm(a, axis=1, keepdims=True)
