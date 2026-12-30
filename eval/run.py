"""질문 세트로 답을 받아 채점한다.

uv run python eval/run.py baseline            처음 앱: 규정은 모른다고 답함
uv run python eval/run.py knowledge           법 질문에 모델이 아는 대로 답하게 했을 때
uv run python eval/run.py checked             지금 앱: 찾은 근거로 답하고 대조함
(rag은 대조를 붙이기 전에 잰 결과라 regrade만 된다)
uv run python eval/run.py regrade baseline    저장된 답을 다시 채점만
"""

import asyncio
import json
import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
import prompts  # noqa: E402
import safety  # noqa: E402
from answer import answer as app_answer, build, full_text, without_sources  # noqa: E402
from library import Library  # noqa: E402
from llm import MODEL, Ollama  # noqa: E402

TODAY = date.today()
PROFILE = {"nickname": "민지", "job": "마케팅", "memory_on": False,
           "start_date": (TODAY - timedelta(days=90)).isoformat()}


AVOID = "- 이 회사의 규정은 몰라요."
KNOW = """- 노동법으로 정해진 것은 아는 대로 숫자와 조건을 넣어 분명하게 답해요. 확인하라고만 하고 끝내지 않아요.
- 이 회사만의 규정은 몰라요."""


async def old_answer(llm, question: str, name: str) -> str:
    """근거를 찾기 전의 앱이 답하던 방식. 비교용."""
    kind = safety.concern(question)
    system = safety.INSTRUCTIONS.get(kind) or prompts.chat_system(PROFILE, [], TODAY)
    if name == "knowledge" and kind is None:
        assert AVOID in system
        system = system.replace(AVOID + " 연차, 급여, 경비는", KNOW + " 그런 건")
    reply = "".join([t async for t in llm.chat(system, [{"role": "user", "content": question}])])
    return reply.strip() + safety.missing_help(kind, reply)


def passed(item: dict, reply: str) -> bool:
    return all(re.search(p, reply) for p in item["must"]) and not any(
        re.search(p, reply) for p in item.get("must_not", [])
    )


def save(name: str, items: list[dict], rows: list[dict]):
    by_id = {item["id"]: item for item in items}
    for row in rows:  # 질문이 늘기 전에 잰 결과도 다시 채점할 수 있게 번호로 찾는다
        row["pass"] = passed(by_id[row["id"]], without_sources(row["reply"]))

    def score(**want):
        hit = [r["pass"] for r in rows if all(r[k] == v for k, v in want.items())]
        return f"{sum(hit)}/{len(hit)}"

    summary = {"model": MODEL, "law": score(kind="law"),
               "law_dev": score(kind="law", split="dev"), "law_test": score(kind="law", split="test"),
               "manual": score(kind="manual"), "unknown": score(kind="unknown"),
               "avg_seconds": round(sum(r["seconds"] for r in rows) / len(rows), 1)}
    out = ROOT / "eval" / "results" / f"{name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1) + "\n")
    print(summary)


async def main(name: str, regrade: bool):
    items = json.loads((ROOT / "eval" / "questions.json").read_text())
    if regrade:
        old = json.loads((ROOT / "eval" / "results" / f"{name}.json").read_text())
        return save(name, items, old["rows"])
    if name not in ("baseline", "knowledge", "checked"):
        raise SystemExit(f"잴 수 없는 방식: {name}")
    llm, rows = Ollama(), []
    library = Library(llm)
    graph = build(llm, library)
    if name == "checked":
        await library.prepare()
    for item in items:
        start = time.perf_counter()
        trace = {}
        if name == "checked":
            pieces = app_answer(graph, PROFILE, [], TODAY, item["question"], [], trace)
            reply = full_text([x async for x in pieces])
        else:
            reply = await old_answer(llm, item["question"], name)
        rows.append({k: item[k] for k in ("id", "kind", "split", "question")}
                    | {"reply": reply, "seconds": round(time.perf_counter() - start, 1)} | trace)
        mark = "O" if passed(item, without_sources(reply)) else "X"
        print(f"{mark} {item['id']}. {item['question']} {trace.get('topic') or ''}\n   {reply}\n", flush=True)
    save(name, items, rows)


args = sys.argv[1:] or ["baseline"]
asyncio.run(main(args[-1], args[0] == "regrade"))
