"""메시지 하나에 답하는 흐름. 앱(app.py)과 채점(eval/run.py)이 같은 코드를 쓴다.

나누기 ─ 법 질문 ─→ 찾기 → 쓰기 → 대조 ─ 맞음 ──────→ 마무리
   │                        ↑      ├─ 처음 틀림 ─┘     ↑
   │                        └──────┘                   │
   │                               └─ 또 틀림 → 원문 안내 ┤
   └─ 그 밖의 이야기 ─→ 대화 ───────────────────────────┘
"""

import os
import re
from collections.abc import AsyncIterator
from datetime import date
from typing import Literal, TypedDict

# LangGraph에 딸려 오는 langsmith가 대화를 외부로 보내지 못하게, 환경 변수가 켜져 있어도 끈다
for _name in ("LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGCHAIN_TRACING"):
    os.environ[_name] = "false"

from langgraph.config import get_stream_writer  # noqa: E402
from langgraph.graph import END, START, StateGraph  # noqa: E402

import check  # noqa: E402
import prompts  # noqa: E402
import safety  # noqa: E402
from library import Library  # noqa: E402
from llm import LLMError, Topic  # noqa: E402
from search import Passage  # noqa: E402

TRIES = 2  # 처음 한 번, 고쳐 쓰기 한 번
QUOTE = 600  # 답 대신 보여줄 원문의 글자 수
SOURCES = "\n\n출처: "
ASKING = re.compile(r"\?|(?<![증화물겁신])(?<!가 )나요|까요|는지|은지|인지|궁금|알려|어디|어떻게|언제|얼마")
LAWISH = re.compile(r"연차|휴가|휴직|수당|월급|급여|임금|시급|퇴직|해고|계약서|근로|노동|휴게|주휴|야근|신고|법")
MARK = re.compile(r"\s*\[(\d+(?:\s*,\s*\d+)*)\]")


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


def split_sources(text: str) -> tuple[str, list[tuple[str, str]]]:
    """답을 본문과 (출처 이름, 시행일이나 발행일)로 나눈다. source_line이 만든 줄이 아니면 그대로 둔다."""
    body, found, tail = text.rpartition(SOURCES)
    items = [re.fullmatch(r"(.+?), ((?:시행일|발행): .+)", x) for x in tail.split(" / ")]
    return (body, [(m[1], m[2]) for m in items]) if found and all(items) else (text, [])


def without_sources(text: str) -> str:
    """지난 답의 출처를 AI에게 다시 보여주면 근거 없이 따라 쓸 수 있다."""
    return text.split(SOURCES)[0]


class State(TypedDict, total=False):
    text: str
    past: list[dict]
    profile: dict
    notes: list[dict]
    today: date
    kind: str | None  # 이번 메시지의 무거운 이야기
    mood: str | None  # 앞 대화까지 본 무거운 이야기
    topic: Topic | None
    passages: list[Passage]
    reply: str
    used: list[int]
    problems: list[str]
    tries: int


def build(llm, library: Library):
    """노드는 화면에 보여줄 것을 (종류, 글)로 흘려보내고, 바뀐 상태만 돌려준다."""

    async def sort(s: State):
        kind = safety.concern(s["text"])
        # 무거운 이야기 뒤의 짧은 대답에도 조심스러운 태도를 이어간다
        recent = [m["content"] for m in s["past"] if m["role"] == "user"][-2:]
        mood = kind or safety.concern("\n".join(recent))
        topic = None
        # 위기에는 검색하느라 늦추지 않고, 묻지 않고 털어놓은 괴롭힘에는 법보다 위로를 먼저 한다
        # 묻는 말도 법에 나올 말도 없는 이야기는 나누지 않고 바로 답한다. 나누는 데 1~3초가 걸린다
        asking = ASKING.search(s["text"])
        if asking and mood in (None, "harassment") or mood is None and LAWISH.search(s["text"]):
            try:
                topic = await llm.sort(s["text"], s["past"][-2:])
            except LLMError:
                pass  # 나누지 못해도 평소처럼 답한다
        return {"kind": kind, "mood": mood, "topic": topic, "tries": 0}

    async def search(s: State):
        get_stream_writer()(("status", "법령과 매뉴얼을 찾아보는 중..." if library.ready
                             else "법령과 매뉴얼을 처음 정리하는 중... 1분쯤 걸려요"))
        return {"passages": await library.find(s["text"], s["topic"].legal_words)}

    async def write(s: State):
        send, used, parts = get_stream_writer(), [], []
        question = s["text"] + (prompts.CONDITIONS if prompts.PERIOD.search(s["text"]) else "")
        if s["tries"]:
            send(("reset", "근거와 다른 부분이 있어 다시 쓰는 중..."))
            # 틀린 답을 보여주고 고치게 하면 숫자만 빼고 틀린 결론은 그대로 두곤 해서, 주의할 점만 알려준다
            question += prompts.caution(s["problems"])
        messages = [*s["past"], {"role": "user", "content": question}][-5:]

        system = prompts.law_system(s["passages"], careful=s["mood"] == "harassment")
        async for piece in hide_marks(llm.chat(system, messages), used):
            parts.append(piece)
            send(("text", piece))
        return {"reply": "".join(parts), "used": used, "tries": s["tries"] + 1}

    def compare(s: State):
        if not s["reply"].strip():  # 빈 답은 app.py가 오류로 알린다
            return {"problems": []}
        asked = " ".join([*(m["content"] for m in s["past"] if m["role"] == "user"), s["text"]])
        return {"problems": check.problems(s["reply"], s["passages"], s["used"], asked)}

    def after_compare(s: State) -> Literal["finish", "write", "quote"]:
        if not s["problems"]:
            return "finish"
        return "write" if s["tries"] < TRIES else "quote"

    def quote(s: State):
        """다시 써도 근거와 맞지 않으면 답 대신 원문을 보여준다."""
        cited = [n for n in s["used"] if 1 <= n <= len(s["passages"])]
        if cited:
            text = s["passages"][cited[0] - 1].text
            text = text[:QUOTE] + ("..." if len(text) > QUOTE else "")
            reply = f"제 답이 근거와 맞는지 확인하지 못해서, 찾은 원문을 그대로 보여드릴게요. 정확한 건 고용노동부 1350에 물어보세요.\n\n{text}"
        else:
            reply = "찾은 자료에서는 답을 확인하지 못했어요. 고용노동부 1350에 물어보면 정확히 알 수 있어요."
        send = get_stream_writer()
        send(("reset", ""))
        send(("text", reply))
        return {"reply": reply, "used": cited[:1]}

    async def talk(s: State):
        send, parts = get_stream_writer(), []
        system = safety.INSTRUCTIONS.get(s["mood"]) or prompts.chat_system(s["profile"], s["notes"], s["today"])
        async for piece in llm.chat(system, [*s["past"], {"role": "user", "content": s["text"]}]):
            parts.append(piece)
            send(("text", piece))
        return {"reply": "".join(parts)}

    def finish(s: State):
        if s["reply"].strip():  # 빈 답에 연락처나 출처만 남지 않게 한다
            tail = safety.missing_help(s["kind"], s["reply"]) + source_line(s.get("passages", []), s.get("used", []))
            if tail:
                get_stream_writer()(("text", tail))
        return {}

    g = StateGraph(State)
    for node in (sort, search, write, compare, quote, talk, finish):
        g.add_node(node.__name__, node)
    g.add_edge(START, "sort")
    g.add_conditional_edges("sort", lambda s: "search" if s["topic"] and s["topic"].kind == "law" else "talk",
                            ["search", "talk"])
    g.add_edge("search", "write")
    g.add_edge("write", "compare")
    g.add_conditional_edges("compare", after_compare)
    g.add_edge("quote", "finish")
    g.add_edge("talk", "finish")
    g.add_edge("finish", END)
    return g.compile()


async def answer(graph, profile: dict, notes: list[dict], today: date, text: str, past: list[dict],
                 trace: dict | None = None) -> AsyncIterator[tuple[str, str]]:
    """화면에 보여줄 것을 차례로 준다.

    text: 답의 조각. status: 기다리는 동안 보여줄 말. reset: 지금까지의 답을 지우고 대신 보여줄 말.
    past는 AI에게 보낼 지난 대화, trace에는 채점할 때 볼 중간 결과를 담는다.
    """
    start = {"text": text, "past": past, "profile": profile, "notes": notes, "today": today}
    trace = {} if trace is None else trace
    async for mode, data in graph.astream(start, stream_mode=["custom", "updates"]):
        if mode == "custom":
            yield data
            continue
        for node, new in data.items():
            if node == "sort":
                trace["topic"] = new["topic"] and new["topic"].model_dump()
            elif node == "search":
                trace["passages"] = [f"{p.source} {p.section}" for p in new["passages"]]
            elif node == "write":
                trace["used"] = new["used"]
                trace.setdefault("drafts", []).append(new["reply"])
            elif node == "compare":
                trace.setdefault("problems", []).append(new["problems"])
            elif node == "quote":
                trace["quoted"] = True


def full_text(events: list[tuple[str, str]]) -> str:
    """받은 것을 모아 마지막에 남는 답을 만든다."""
    out = ""
    for kind, piece in events:
        out = "" if kind == "reset" else out + piece if kind == "text" else out
    return out.strip()
