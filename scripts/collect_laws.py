"""국가법령정보센터에서 현행 법령을 받아 laws/에 조문별 Markdown으로 저장한다.

uv run python scripts/collect_laws.py
"""

import html
import re
from datetime import date
from pathlib import Path
from urllib.parse import quote

import httpx

OUT = Path(__file__).parent.parent / "laws"
SITE = "https://www.law.go.kr"
LAWS = [
    "근로기준법",
    "근로기준법 시행령",
    "최저임금법",
    "근로자퇴직급여 보장법",
    "남녀고용평등과 일ㆍ가정 양립 지원에 관한 법률",
]
ARTICLE = re.compile(r"^(제\d+조(?:의\d+)?)\(([^)]*(?:\([^)]*\)[^)]*)*)\)\s*(.*)$")
HEADING = re.compile(r"^제\d+(장|절|관)(의\d+)?\s")


def to_lines(page: str) -> list[str]:
    page = re.sub(r"<(script|style)\b.*?</\1>", "", page, flags=re.S)
    page = re.sub(r"<(br|/p|/div|/li|/h\d)[^>]*>", "\n", page)
    text = html.unescape(re.sub(r"<[^>]+>", "", page))
    return [x for x in (re.sub(r"\s+", " ", x).strip() for x in text.split("\n")) if x]


def expire(article: list, note: str, today: date):
    """'2022년 12월 31일까지 유효함' 표시를 반영한다. 끝난 조항은 원문에 남아 있어도 답의 근거로 쓰면 안 된다."""
    m = re.search(r"(\d{4})년 (\d{1,2})월 (\d{1,2})일까지 유효함", note)
    if not m or date(int(m[1]), int(m[2]), int(m[3])) >= today:
        return
    number, _, body = article
    gone = f"({m[0].removesuffix('함')}했고 지금은 적용되지 않는다)"
    if " 중 " in note:  # 조항의 일부만 끝난 경우는 잘라낼 곳을 정할 수 없어 표시만 남긴다
        body.append(note)
    elif marks := [chr(0x245F + int(n)) for n in re.findall(rf"{number}제(\d+)항", note)]:
        kept, skip = [], False
        for line in body:
            if re.match(r"[①-⑳]", line):
                skip = line[0] in marks
                if skip:
                    kept.append(f"{line[0]} {gone}")
            if not skip:
                kept.append(line)
        body[:] = kept
    else:
        body.clear()


def parse_articles(page: str) -> list[tuple[str, str, str]]:
    """(조, 제목, 본문) 목록. 부칙과 개정 이력 표시는 뺀다."""
    articles, current = [], None
    for line in to_lines(page):
        if re.search(r"부\s?칙 <", line):
            break
        if HEADING.match(line):
            current = None
        elif m := ARTICLE.match(line):
            current = [m[1], m[2], [m[3]]]
            articles.append(current)
        elif line.startswith("["):  # [시행일], [본조신설] 뒤는 조문이 아니다
            if current:
                expire(current, line, date.today())
            current = None
        elif current:
            current[2].append(line)
    out = []
    for number, title, body in articles:
        text = re.sub(r"\s*<(개정|신설|삭제)?[^<>]*\d{4}\. ?\d+\. ?\d+\.[^<>]*>", "", "\n".join(body))
        if text.strip() and not text.startswith("삭제"):
            out.append((number, title, text.strip()))
    return out


def main():
    OUT.mkdir(exist_ok=True)
    with httpx.Client(headers={"User-Agent": "Mozilla/5.0"}, follow_redirects=True, timeout=30) as web:
        for name in LAWS:
            url = f"{SITE}/법령/{quote(name.replace(' ', ''))}"
            page = web.get(url).raise_for_status().text
            seq = re.search(r'id="lsiSeq" value="(\d+)"', page)[1]
            day = re.search(r'id="frm_efYd"[^>]*value="(\d{8})"', page)[1]
            body = web.get(f"{SITE}/LSW/lsInfoR.do", params={"lsiSeq": seq, "efYd": day}).raise_for_status()
            articles = parse_articles(body.text)
            if len(articles) < 10:
                raise SystemExit(f"{name}: 조문을 제대로 읽지 못했습니다. 사이트 구조가 바뀌었는지 확인하세요.")
            head = f"# {name}\n\n시행일: {day[:4]}-{day[4:6]}-{day[6:]}\n원문: {SITE}/LSW/lsInfoP.do?lsiSeq={seq}\n"
            parts = [f"\n## {n}({t})\n\n{b}\n" for n, t, b in articles]
            (OUT / f"{name.replace(' ', '_')}.md").write_text(head + "".join(parts))
            print(f"{name}: 시행 {day}, 조문 {len(articles)}개")


if __name__ == "__main__":
    main()
