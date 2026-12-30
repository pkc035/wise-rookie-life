"""메시지 하나에 답한다: 어떤 이야기인지 나누고, 법 질문이면 근거를 찾아 출처와 함께 답한다.

앱(app.py)과 채점(eval/run.py)이 같은 코드를 쓴다.
"""

import asyncio
import re
from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import date
from itertools import zip_longest

import numpy as np

import prompts
import safety
from llm import EMBED_MODEL, LLMError
from search import CACHE, MeaningSearch, Passage, WordSearch, load, unit

EACH = 3  # 낱말 검색과 뜻 검색에서 각각 가져올 개수
LIMIT = 3000  # 모델에게 보여줄 근거의 글자 수. 6,000자를 읽는 데 26초가 걸려서 줄인다
PIECE, KEEP = 200, 3  # 매뉴얼 한 쪽에서 남길 조각의 크기와 개수
SOURCES = "\n\n출처: "
ASKING = re.compile(r"\?|나요|까요|는지|은지|인지|궁금|알려|어디|어떻게|언제|얼마")
MARK = re.compile(r"\s*\[(\d+(?:\s*,\s*\d+)*)\]")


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


async def hide_marks(pieces: AsyncIterator[str], used: list[int]) -> AsyncIterator[str]:
    """[1] 같은 번호를 화면에서 빼고 used에 모은다. 번호가 여러 조각으로 나뉘어 와도 된다."""
    held = ""
    async for piece in pieces:
        held += piece
        for m in MARK.finditer(held):
            used += [int(n) for n in m[1].split(",")]
        held = MARK.sub("", held)
        # 번호가 시작됐을 수 있는 끝부분은 다음 조각을 볼 때까지 들고 있는다
        cut = re.search(r"\s*(\[[\d,\s]*)?$", held).start()
        if cut:
            yield held[:cut]
            held = held[cut:]
    if held.strip():
        yield held


def source_line(passages: list[Passage], used: list[int]) -> str:
    cited = [passages[n - 1] for n in dict.fromkeys(used) if 1 <= n <= len(passages)]
    return SOURCES + " / ".join(f"{p.cite}, {p.version}" for p in cited) if cited else ""


def without_sources(text: str) -> str:
    """지난 답의 출처를 AI에게 다시 보여주면 근거 없이 따라 쓸 수 있다."""
    return text.split(SOURCES)[0]


async def answer(llm, library: Library, profile: dict, notes: list[dict], today: date,
                 text: str, past: list[dict], trace: dict | None = None) -> AsyncIterator[tuple[str, str]]:
    """("text", 답의 조각)이나 ("status", 기다리는 동안 보여줄 말)을 차례로 준다.

    past: AI에게 보낼 지난 대화. trace에는 채점할 때 볼 중간 결과를 담는다.
    """
    trace = {} if trace is None else trace
    kind = safety.concern(text)
    # 무거운 이야기 뒤의 짧은 대답에도 조심스러운 태도를 이어간다
    recent = [m["content"] for m in past if m["role"] == "user"][-2:]
    mood = kind or safety.concern("\n".join(recent))
    messages = [*past, {"role": "user", "content": text}]

    topic = None
    # 위기에는 검색하느라 늦추지 않고, 묻지 않고 털어놓은 괴롭힘에는 법보다 위로를 먼저 한다
    if mood is None or (mood == "harassment" and ASKING.search(text)):
        try:
            topic = await llm.sort(text, past[-2:])
        except LLMError:
            pass  # 나누지 못해도 평소처럼 답한다
    trace["topic"] = topic and topic.model_dump()

    if topic and topic.kind == "law":
        yield "status", "법령과 매뉴얼을 찾아보는 중..." if library.ready else "법령과 매뉴얼을 처음 정리하는 중... 1분쯤 걸려요"
        passages = await library.find(text, topic.legal_words)
        trace["passages"] = [f"{p.source} {p.section}" for p in passages]
        used, parts = [], []
        system = prompts.law_system(passages, careful=mood == "harassment")
        async for piece in hide_marks(llm.chat(system, messages[-5:]), used):
            parts.append(piece)
            yield "text", piece
        trace["used"] = used
        tail = source_line(passages, used)
    else:
        tail, parts = "", []
        system = safety.INSTRUCTIONS.get(mood) or prompts.chat_system(profile, notes, today)
        async for piece in llm.chat(system, messages):
            parts.append(piece)
            yield "text", piece
    if (reply := "".join(parts)).strip():  # 빈 답에 연락처나 출처만 남지 않게 한다
        tail = safety.missing_help(kind, reply) + tail
        if tail:
            yield "text", tail
