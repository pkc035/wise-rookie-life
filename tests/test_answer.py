import asyncio
from datetime import date

import pytest

import prompts
from answer import answer, build, full_text, hide_marks, source_line, without_sources
from check import problems
from library import LIMIT, Library
from llm import Demo, LLMError, Topic
from search import Passage

TODAY = date(2026, 12, 30)
PROFILE = {"nickname": "민지", "job": "", "start_date": "2026-12-01", "memory_on": True}
LAW = Passage("근로기준법", "제60조", "연차 유급휴가", "연차는 15일의 유급휴가로 한다.", "시행일: 2026-12-10", "https://x")
PAGE = Passage("매뉴얼", "42쪽", "", "\n".join(f"{i}번째 회식 이야기 " * 8 for i in range(60)), "발행: 2026년 7월", "https://y")


class Fake(Demo):
    def __init__(self, kind="law", reply=("15일", "이에요 [", "1", "]."), sort_fails=False):
        self.kind, self.reply, self.sort_fails, self.system, self.sorted = kind, reply, sort_fails, None, 0

    async def sort(self, text, past):
        self.sorted += 1
        if self.sort_fails:
            raise LLMError("x")
        return Topic(kind=self.kind, legal_words="연차")

    async def embed(self, texts):
        return [[1.0, float("연차" in t), float("회식" in t)] for t in texts]

    async def chat(self, system, messages):
        self.system, self.messages = system, messages
        reply = self.reply.pop(0) if self.reply and isinstance(self.reply[0], list) else self.reply
        for piece in reply:
            yield piece


def run(llm, text, tmp_path, past=()):
    async def go():
        library = Library(llm, [LAW, PAGE], cache=tmp_path / "v.npz")
        return [x async for x in answer(build(llm, library), PROFILE, [], TODAY, text, list(past))]
    events = asyncio.run(go())
    return full_text(events), [t for kind, t in events if kind == "status"]


def test_law_answer_shows_its_source_and_hides_numbers(tmp_path):
    llm = Fake()
    reply, status = run(llm, "연차는 며칠이에요?", tmp_path)
    assert reply == "15일이에요.\n\n출처: 근로기준법 제60조(연차 유급휴가), 시행일: 2026-12-10"
    assert "처음" in status[0] and "[1] 근로기준법 제60조" in llm.system
    assert "처음" not in run(llm, "연차는 며칠이에요?", tmp_path)[1][0]
    assert len(llm.system.split("자료 (참고할")[1]) < LIMIT + 200


def test_other_talk_does_not_search(tmp_path):
    llm = Fake("company", ["몰라요."])
    assert run(llm, "재택은 며칠 돼요?", tmp_path) == ("몰라요.", [])
    assert llm.system == prompts.chat_system(PROFILE, [], TODAY)


def test_sorting_failure_still_answers(tmp_path):
    assert run(Fake(reply=["네."], sort_fails=True), "연차는요?", tmp_path) == ("네.", [])


@pytest.mark.parametrize("text, sorts", [("죽고 싶은데 연차 쓸 수 있어요?", 0), ("선배가 욕설을 해요. 힘들어요", 0),
                                         ("욕설도 괴롭힘이에요?", 1)])
def test_comfort_comes_before_law(tmp_path, text, sorts):
    llm = Fake(reply=["네."])
    reply, _ = run(llm, text, tmp_path)
    assert llm.sorted == sorts
    assert "109" in reply or "1350" in reply


def test_empty_answer_stays_empty(tmp_path):
    assert run(Fake(reply=[]), "욕설도 괴롭힘이에요?", tmp_path)[0] == ""


def test_marks_split_anywhere_are_removed_and_other_brackets_stay():
    async def go(text):
        async def one_by_one():
            for ch in text:
                yield ch
        used = []
        return "".join([t async for t in hide_marks(one_by_one(), used)]), used
    assert asyncio.run(go("가요 [1, 3]. 나 [날짜]까지 [2]")) == ("가요. 나 [날짜]까지", [1, 3, 2])


def test_made_up_numbers_give_no_source_and_sources_are_not_sent_back():
    assert source_line([LAW], [7, 0]) == ""
    assert without_sources("답" + source_line([LAW], [1])) == "답"


def test_wrong_number_is_rewritten_once(tmp_path):
    llm = Fake(reply=[["연차는 20일이에요 [1]."], ["연차는 15일이에요 [1]."]])
    reply, _ = run(llm, "연차는 며칠이에요?", tmp_path)
    assert reply.startswith("연차는 15일이에요.\n\n출처: 근로기준법 제60조") and "20일" not in reply
    # 틀린 답 자체는 보여주지 않고 주의할 점만 알려준다
    assert len(llm.messages) == 1 and "- 20일" in llm.messages[0]["content"]


@pytest.mark.parametrize("bad, shown", [("연차는 20일이에요 [1].", LAW.text), ("연차는 많아요.", "확인하지 못했어요")])
def test_still_wrong_shows_the_original_instead(tmp_path, bad, shown):
    llm = Fake(reply=[[bad], [bad], ["세 번째는 없어야 한다"]])
    reply, _ = run(llm, "연차는 며칠이에요?", tmp_path)
    assert shown in reply and "1350" in reply and bad[:8] not in reply and len(llm.reply) == 1


@pytest.mark.parametrize("reply, wrong", [
    ("50% 더 받아요", 0), ("100분의 50이에요", 0), ("1년에 15일, 3개월이에요. 1350에 물어보세요", 0), ("제60조예요", 0),
    ("질문하신 91일은요", 0), ("50일이에요", 1), ("16일이에요", 1), ("제61조예요", 1), ("30명 미만은 8시간이에요", 2),
    ("2026년 7월 1일 시행이에요", 0), ("2025년 시행이에요", 1),
])
def test_numbers_and_articles_are_compared_with_units(reply, wrong):
    p = Passage("근로기준법", "제60조", "가", "1년에 15일, 3개월, 통상임금의 100분의 50", "시행일: 2026-07-01", "u")
    assert len(problems(reply, [p], [1], "91일 됐어요")) == wrong


def test_nothing_is_sent_to_langsmith():
    from langsmith.utils import tracing_is_enabled
    assert not tracing_is_enabled()


@pytest.mark.parametrize("text, sorts", [("오늘도 출장이라 짜증나요", 0), ("고마워요", 0), ("이거 원래 되나요", 1),
                                         ("퇴직금 못 받았어요", 1), ("뭐라고 말하죠?", 1)])
def test_only_possible_questions_are_sorted(tmp_path, text, sorts):
    llm = Fake("talk", ["네."])
    run(llm, text, tmp_path)
    assert llm.sorted == sorts


def test_period_in_the_question_is_checked_against_conditions(tmp_path):
    past = [{"role": "user", "content": "입사 두 달이에요"}, {"role": "assistant", "content": "네."}]
    for text, added in [("입사 석 달인데 연차는 며칠이에요?", prompts.CONDITIONS), ("연차는 며칠이에요?", "")]:
        llm = Fake()
        run(llm, text, tmp_path, past)
        assert llm.messages == [*past, {"role": "user", "content": text + added}]
