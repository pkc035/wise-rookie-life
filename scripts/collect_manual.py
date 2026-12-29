"""고용노동부 「직장 내 괴롭힘 예방･대응 매뉴얼」 PDF를 쪽별 Markdown으로 저장한다.

https://www.data.go.kr/data/15165858/fileData.do 에서 PDF를 받은 뒤
uv run python scripts/collect_manual.py 받은파일.pdf
"""

import re
import sys
from pathlib import Path

from pypdf import PdfReader

OUT = Path(__file__).parent.parent / "manual" / "직장_내_괴롭힘_예방･대응_매뉴얼.md"
HEAD = """# 직장 내 괴롭힘 예방･대응 매뉴얼

발행: 고용노동부, 2026년 7월
원문: https://www.data.go.kr/data/15165858/fileData.do
이용 조건: 공공누리 제1유형(출처표시). PDF에서 글자만 뽑았고 표와 그림의 모양은 빠져 있다.
"""


def clean(text: str) -> str:
    text = re.sub(r"[\ue000-\uf8ff]", "-", text)  # 글머리표가 전용 글꼴로 들어 있다
    lines = (re.sub(r"\s+", " ", x).strip() for x in text.split("\n"))
    return "\n".join(x for x in lines if x and x != "-")


def pages(texts: list[str]) -> list[tuple[int, str]]:
    """(책에 찍힌 쪽번호, 본문). 쪽번호가 없는 표지, 차례, 장 표지는 뺀다."""
    out = []
    for text in texts:
        lines = clean(text).split("\n")
        number = next((x for x in lines[:3] if re.fullmatch(r"\d{1,3}", x)), None)
        if number is None:
            continue
        lines.remove(number)
        body = "\n".join(lines[1:])  # 첫 줄은 모든 쪽에 되풀이되는 머리글
        if len(body) > 40:
            out.append((int(number), body))
    return out


def main(path: str):
    found = pages([p.extract_text() or "" for p in PdfReader(path).pages])
    numbers = [n for n, _ in found]
    if len(found) < 100 or numbers != sorted(set(numbers)):
        raise SystemExit("쪽번호를 제대로 읽지 못했습니다. 다른 판의 PDF인지 확인하세요.")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(HEAD + "".join(f"\n## {n}쪽\n\n{body}\n" for n, body in found))
    print(f"{len(found)}쪽 저장 ({numbers[0]}~{numbers[-1]}쪽)")


if __name__ == "__main__":
    main(sys.argv[1])
