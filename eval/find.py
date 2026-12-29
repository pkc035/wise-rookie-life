"""정답 조문이나 쪽을 검색이 찾아내는지 잰다.  uv run python eval/find.py"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from search import Search, load  # noqa: E402


def main():
    engine = Search(load())
    items = [x for x in json.loads((ROOT / "eval" / "questions.json").read_text()) if x["kind"] != "unknown"]
    rows = []
    for item in items:
        names = [(p.source, p.section) for p, _ in engine.find(item["question"], len(engine.passages))]
        gold = (item["law"], item["article"])
        rank = names.index(gold) + 1 if gold in names else None
        rows.append({k: item[k] for k in ("id", "kind", "split", "question")}
                    | {"gold": " ".join(gold), "rank": rank, "top": [" ".join(n) for n in names[:5]]})

    def hit(k, **want):
        found = [r["rank"] is not None and r["rank"] <= k for r in rows if all(r[a] == b for a, b in want.items())]
        return f"{sum(found)}/{len(found)}"

    groups = {"all": {}, "law": {"kind": "law"}, "manual": {"kind": "manual"},
              "dev": {"split": "dev"}, "test": {"split": "test"}}
    summary = {name: {f"top{k}": hit(k, **want) for k in (1, 3, 5, 10)} for name, want in groups.items()}
    out = ROOT / "eval" / "results" / "search_words.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1) + "\n")
    print(f"조문과 쪽 {len(engine.passages)}개")
    for name, s in summary.items():
        print(name, s)
    for r in rows:
        if r["rank"] is None or r["rank"] > 3:
            print(f"  {r['rank']}위 {r['id']}. {r['question']} | 정답 {r['gold']} | 1위 {r['top'][0] if r['top'] else '-'}")


main()
