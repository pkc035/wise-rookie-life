"""질문 세트로 답을 받아 채점한다.  uv run python eval/run.py baseline"""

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
from llm import MODEL, Ollama  # noqa: E402

TODAY = date.today()
PROFILE = {"nickname": "민지", "job": "마케팅", "memory_on": False,
           "start_date": (TODAY - timedelta(days=90)).isoformat()}


async def answer(llm, question: str) -> str:
    """app.py와 같은 순서로 답을 만든다."""
    kind = safety.concern(question)
    system = safety.INSTRUCTIONS.get(kind) or prompts.chat_system(PROFILE, [], TODAY)
    reply = "".join([t async for t in llm.chat(system, [{"role": "user", "content": question}])])
    return reply.strip() + safety.missing_help(kind, reply)


def passed(item: dict, reply: str) -> bool:
    return all(re.search(p, reply) for p in item["must"]) and not any(
        re.search(p, reply) for p in item.get("must_not", [])
    )


async def main(name: str):
    llm, rows = Ollama(), []
    for item in json.loads((ROOT / "eval" / "questions.json").read_text()):
        start = time.perf_counter()
        reply = await answer(llm, item["question"])
        ok = passed(item, reply)
        rows.append({"id": item["id"], "kind": item["kind"], "split": item["split"], "pass": ok,
                     "seconds": round(time.perf_counter() - start, 1),
                     "question": item["question"], "reply": reply})
        print(f"{'O' if ok else 'X'} {item['id']}. {item['question']}\n   {reply}\n", flush=True)

    def score(**want):
        hit = [r["pass"] for r in rows if all(r[k] == v for k, v in want.items())]
        return f"{sum(hit)}/{len(hit)}"

    summary = {"model": MODEL, "date": TODAY.isoformat(), "law": score(kind="law"),
               "law_dev": score(kind="law", split="dev"), "law_test": score(kind="law", split="test"),
               "unknown": score(kind="unknown"),
               "avg_seconds": round(sum(r["seconds"] for r in rows) / len(rows), 1)}
    out = ROOT / "eval" / "results" / f"{name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1) + "\n")
    print(summary)


asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "baseline"))
