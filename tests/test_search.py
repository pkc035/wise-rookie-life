import asyncio

import pytest

from scripts.collect_manual import pages
from search import MeaningSearch, WordSearch, grams, load


@pytest.fixture(scope="module")
def engine():
    return WordSearch(load())


def test_loads_every_article_and_page_with_its_source(engine):
    assert len({(p.source, p.section) for p in engine.passages}) == len(engine.passages) == 508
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
