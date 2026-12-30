"""질문과 관련 있는 법령과 매뉴얼을 찾아, 모델이 읽을 만큼만 추린다."""

import asyncio
from dataclasses import replace
from itertools import zip_longest

import numpy as np

from llm import EMBED_MODEL
from search import CACHE, MeaningSearch, Passage, WordSearch, load, unit

EACH = 3  # 낱말 검색과 뜻 검색에서 각각 가져올 개수
LIMIT = 3000  # 모델에게 보여줄 근거의 글자 수. 6,000자를 읽는 데 26초가 걸려서 줄인다
PIECE, KEEP = 200, 3  # 매뉴얼 한 쪽에서 남길 조각의 크기와 개수


class Library:
    """법령과 매뉴얼. 처음 쓸 때 한 번만 준비한다."""

    def __init__(self, llm, passages: list[Passage] | None = None, **options):
        self.llm, self.passages, self.options = llm, passages, options
        self.words = self.meaning = None
        self.lock = asyncio.Lock()

    @property
    def ready(self) -> bool:
        """전에 정리해둔 자료가 있어 바로 찾을 수 있는지."""
        return self.meaning is not None or self.options.get("cache", CACHE).exists()

    async def prepare(self):
        async with self.lock:
            if self.meaning is None:
                passages = self.passages or load()
                self.words = WordSearch(passages)
                self.meaning = await MeaningSearch.build(passages, self.llm.embed, EMBED_MODEL, **self.options)

    async def find(self, question: str, legal: str) -> list[Passage]:
        """두 검색은 서로 다른 것을 놓치므로 반반씩 가져온다."""
        await self.prepare()
        both = f"{question} {legal}"
        close, same = await self.meaning.find(both, EACH), self.words.find(both, EACH)
        found, size = [], 0
        for p in dict.fromkeys(p for pair in zip_longest(close, same) for p, _ in filter(None, pair)):
            p = await self.shorten(p, both)
            if found and size + len(p.text) > LIMIT:
                continue
            found.append(p)
            size += len(p.text)
        return found

    async def shorten(self, p: Passage, question: str) -> Passage:
        """매뉴얼은 한 쪽에 여러 이야기가 섞여 있어 관련 있는 조각만 남긴다. 법 조문은 예외 조항이 빠지지 않게 그대로 둔다."""
        parts = pieces_of(p.text) if p.section.endswith("쪽") else []
        if len(parts) <= KEEP:
            return p
        v = unit(await self.llm.embed([question, *(f"{p.cite}\n{x}" for x in parts)]))
        best = sorted(np.argsort(-(v[1:] @ v[0]))[:KEEP])
        return replace(p, text="\n...\n".join(parts[i] for i in best))


def pieces_of(text: str) -> list[str]:
    out = [""]
    for line in text.split("\n"):
        if out[-1] and len(out[-1]) + len(line) > PIECE:
            out.append("")
        out[-1] += line + "\n"
    return [x.strip() for x in out]
