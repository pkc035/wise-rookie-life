"""정답 조문이나 쪽을 검색이 찾아내는지 잰다.

uv run python eval/find.py words      낱말 검색
uv run python eval/find.py meaning    뜻 검색(Ollama 필요)
"""

import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from llm import EMBED_MODEL, Ollama  # noqa: E402
from search import MeaningSearch, WordSearch, load  # noqa: E402


async def main(name: str):
    passages = load()
    start = time.perf_counter()
    if name == "meaning":
        engine = await MeaningSearch.build(passages, Ollama().embed, EMBED_MODEL)
        find = engine.find
    else:
        engine = WordSearch(passages)

        async def find(question, k):
            return engine.find(question, k)
    print(f"조문과 쪽 {len(passages)}개, 준비 {time.perf_counter() - start:.1f}초")

    items = [x for x in json.loads((ROOT / "eval" / "questions.json").read_text()) if x["kind"] != "unknown"]
    rows, start = [], time.perf_counter()
    for item in items:
        names = [(p.source, p.section) for p, _ in await find(item["question"], len(passages))]
        gold = (item["law"], item["article"])
        rows.append({k: item[k] for k in ("id", "kind", "split", "question")}
                    | {"gold": " ".join(gold), "rank": names.index(gold) + 1 if gold in names else None,
                       "top": [" ".join(n) for n in names[:5]]})
    seconds = (time.perf_counter() - start) / len(items)

    def hit(k, want):
        found = [r["rank"] is not None and r["rank"] <= k for r in rows if all(r[a] == b for a, b in want.items())]
        return f"{sum(found)}/{len(found)}"

    groups = {"all": {}, "law": {"kind": "law"}, "manual": {"kind": "manual"},
              "dev": {"split": "dev"}, "test": {"split": "test"}}
    summary = {g: {f"top{k}": hit(k, want) for k in (1, 3, 5, 10)} for g, want in groups.items()}
    out = ROOT / "eval" / "results" / f"search_{name}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1) + "\n")
    for g, s in summary.items():
        print(g, s)
    print(f"질문 하나에 {seconds:.3f}초")
    for r in rows:
        if r["rank"] is None or r["rank"] > 3:
            print(f"  {r['rank']}위 {r['id']}. {r['question']} | 정답 {r['gold']} | 1위 {r['top'][0] if r['top'] else '-'}")


asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "meaning"))
