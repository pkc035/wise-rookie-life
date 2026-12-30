import asyncio

import pytest

from scripts.collect_laws import parse_articles
from scripts.collect_manual import pages
from search import MeaningSearch, WordSearch, grams, load


@pytest.fixture(scope="module")
def engine():
    return WordSearch(load())


def test_loads_every_article_and_page_with_its_source(engine):
    assert len({(p.source, p.section) for p in engine.passages}) == len(engine.passages) == 507
    assert all(p.text and p.version and p.url.startswith("https://") for p in engine.passages)
    cites = {p.cite for p in engine.passages}
    assert "근로기준법 제60조(연차 유급휴가)" in cites
    assert "직장 내 괴롭힘 예방･대응 매뉴얼 42쪽" in cites


def test_finds_the_article_that_shares_words(engine):
    # 1위는 이름이 거의 같은 배우자 유산ㆍ사산휴가 조문이다
    assert "제18조의2" in [p.section for p, _ in engine.find("배우자 출산휴가는 며칠이에요?", 3)]


def test_best_match_first_and_no_match_is_empty(engine):
    scores = [s for _, s in engine.find("해고 예고", 5)]
    assert len(scores) == 5 and scores == sorted(scores, reverse=True)
    assert engine.find("zzz") == [] and engine.find("") == []


def test_grams_ignore_particles_enough_to_overlap():
    assert set(grams("연차를")) & set(grams("연차가")) == {"연차"}


def test_manual_page_number_comes_from_the_book():
    body = "본문입니다. " * 10
    assert pages(["표지", f"머리글\n42\n\uf0a3 {body}"]) == [(42, f"- {body.strip()}")]


def test_meaning_search_orders_by_closeness_and_reuses_saved_vectors(engine, tmp_path):
    calls = []

    async def embed(texts):
        calls.append(len(texts))
        return [[2.0, 0.0] if "연차" in t else [0.0, 3.0] if "퇴직" in t else [1.0, 1.0] for t in texts]

    async def run(passages, model="m"):
        s = await MeaningSearch.build(passages, embed, model, tmp_path / "v.npz")
        return await s.find("퇴직하고 싶어요", 2)

    passages = [p for p in engine.passages if p.section in ("제60조", "제36조")][:2]
    first = asyncio.run(run(passages))
    assert len(first) == 2 and first[0][1] >= first[1][1]
    assert asyncio.run(run(passages)) == first
    assert calls == [2, 1, 1]  # 두 번째에는 질문만 계산한다
    asyncio.run(run(passages, "other"))
    assert calls == [2, 1, 1, 2, 1]  # 모델이 바뀌면 다시 만든다


def test_expired_clauses_are_not_used_as_evidence(engine):
    page = "<br>".join(["제1조(가) ① 남는다.", "② 끝났다.", "1. 끝난 조건", "③ 남는다.",
                        "[제1조제2항의 개정규정은 2022년 12월 31일까지 유효함]",
                        "제2조(나) 모두 끝났다.", "[제2조의 개정규정은 2007년 6월 30일까지 유효함]",
                        "제3조(다) 아직이다.", "[제3조의 개정규정은 2999년 1월 1일까지 유효함]"])
    found = {n: t for n, _, t in parse_articles(page)}
    assert set(found) == {"제1조", "제3조"}
    assert "끝난 조건" not in found["제1조"] and "③ 남는다." in found["제1조"]
    texts = {(p.source, p.section): p.text for p in engine.passages}
    assert "8시간을 초과하지 아니하는" not in texts["근로기준법", "제53조"]
    assert ("근로기준법", "제16조") not in texts
