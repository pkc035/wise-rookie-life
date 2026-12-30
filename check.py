"""답에 나온 숫자와 조항이 찾은 근거에 있는지 코드로 대조한다.

숫자와 조항 번호만 본다. 조문을 잘못 해석한 답은 잡지 못한다.
"""

import re

from search import Passage

UNIT = r"퍼센트|%|개월|시간|만\s?원|[년월일시분주명회배조항호원세쪽]"
NUMBER = re.compile(rf"(\d[\d,]*(?:\.\d+)?)\s*({UNIT})?")
ARTICLE = re.compile(r"제\d+조(?:의\d+)?")
SAME = {"퍼센트": "%", "개월": "월"}


def numbers(text: str) -> set[tuple[str, str]]:
    text = re.sub(r"100분의\s*(\d+)", r"\1%", text)
    out = set()
    for number, unit in NUMBER.findall(text):
        unit = re.sub(r"\s", "", unit)
        out.add((number.replace(",", "").lstrip("0") or "0", SAME.get(unit, unit)))
    return out


def problems(reply: str, passages: list[Passage], used: list[int], question: str) -> list[str]:
    """근거와 맞지 않는 점. 없으면 빈 목록."""
    if not any(1 <= n <= len(passages) for n in used):
        return ["근거로 쓴 자료의 번호가 없다"]
    reply = reply.replace("1350", "")  # 지시문이 알려준 상담 전화
    source = " ".join([question, *(f"{p.cite} {p.version} {p.text}" for p in passages)])
    source += re.sub(r"(\d{4})-(\d{2})-(\d{2})", r" \1년 \2월 \3일", source)  # 시행일
    known = numbers(source)
    plain = {n for n, _ in known}
    out = [f"{n}{unit}: 자료와 질문에 없다" for n, unit in sorted(numbers(ARTICLE.sub("", reply)))
           if (n, unit) not in known and (unit or n not in plain)]
    out += [f"{a}: 자료에 없는 조항이다" for a in sorted(set(ARTICLE.findall(reply)) - set(ARTICLE.findall(source)))]
    return out
