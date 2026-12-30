import json
from datetime import date, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient

import prompts
import safety
from answer import source_line, split_sources
from app import create_app, history_for_api, originals
from llm import Demo, LLMError, Ollama
from search import load
from store import Store

TODAY = date.today()


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "t.db")


def client_for(store, llm=None, **profile):
    c = TestClient(create_app(store, llm or Demo()))
    body = {"nickname": "민지", "start_date": TODAY.isoformat(), **profile}
    assert c.put("/api/profile", json=body).status_code == 200
    return c


def send(c, text):
    r = c.post("/api/chat", json={"text": text})
    assert r.status_code == 200
    return [json.loads(x) for x in r.text.splitlines()]


def test_needs_profile_first(store):
    c = TestClient(create_app(store, Demo()))
    assert c.post("/api/chat", json={"text": "안녕"}).status_code == 409
    assert c.post("/api/greet").status_code == 409


def test_greets_once_a_day(store):
    c = client_for(store)
    assert "첫 출근" in c.post("/api/greet").json()["messages"][0]["text"]
    assert len(c.post("/api/greet").json()["messages"]) == 1


def test_remembers_then_asks_back_once(store):
    c = client_for(store)
    events = send(c, "내일 발표가 걱정돼요")
    assert [e["type"] for e in events][-2:] == ["done", "notes"]
    assert "발표는 어땠어요" in c.post("/api/greet").json()["messages"][-1]["text"]
    assert store.take_due_note(TODAY) is None


def test_does_not_ask_before_the_day(store):
    store.add_note("발표", TODAY + timedelta(days=1), "어땠어요?")
    assert store.take_due_note(TODAY) is None
    assert store.take_due_note(TODAY + timedelta(days=3))["text"] == "발표"


def test_memory_off_neither_saves_nor_uses_notes(store):
    store.add_note("비밀 이야기", TODAY, "비밀은 어땠어요?")
    c = client_for(store, memory_on=False)
    assert send(c, "내일 발표가 걱정돼요")[-1]["type"] == "done"
    assert len(store.notes()) == 1
    assert "비밀" not in c.post("/api/greet").json()["messages"][-1]["text"]
    assert "비밀" not in prompts.chat_system(store.profile(), store.notes(), TODAY)


def test_failed_reply_is_not_saved(store):
    class Broken(Demo):
        async def chat(self, system, messages):
            yield "반쯤"
            raise LLMError("끊겼어요")

    events = send(client_for(store, Broken()), "안녕")
    assert events[-1] == {"type": "error", "message": "끊겼어요"}
    assert store.messages() == []


def test_failed_memory_keeps_reply(store):
    class Forgetful(Demo):
        async def extract(self, *a):
            raise LLMError("실패")

    assert send(client_for(store, Forgetful()), "안녕")[-1]["type"] == "memory_error"
    assert len(store.messages()) == 2


def test_history_starts_with_user_and_reaches_ai(store):
    seen = {}

    class Spy(Demo):
        async def chat(self, system, messages):
            seen.update(system=system, messages=messages)
            yield "네"

    c = client_for(store, Spy(), job="디자인")
    c.post("/api/greet")
    send(c, "안녕")
    assert [m["role"] for m in seen["messages"]] == ["user", "assistant", "user"]
    assert "디자인" in seen["system"] and "입사 1일 차" in seen["system"]


def test_delete_note_and_wipe(store):
    c = client_for(store)
    send(c, "발표 걱정")
    assert c.delete(f"/api/notes/{store.notes()[0]['id']}").json()["notes"] == []
    c.delete("/api/everything")
    s = c.get("/api/state").json()
    assert s["profile"] is None and s["messages"] == []


def test_rejects_other_hosts(store):
    c = client_for(store)
    assert c.get("/api/state", headers={"host": "evil.example"}).status_code == 400


def ollama(handler):
    return Ollama("test-model", httpx.MockTransport(handler))


def ndjson(*items):
    return httpx.Response(200, text="".join(json.dumps(i) + "\n" for i in items))


def said(text, **extra):
    return {"message": {"role": "assistant", "content": text}, "done": False, **extra}


END = said("", done=True, done_reason="stop")


def test_ollama_chat_and_memory(store):
    bodies = []

    def handler(req):
        body = json.loads(req.content)
        bodies.append(body)
        if "format" in body:
            note = {"text": "면담 예정", "event_on": TODAY.isoformat(),
                    "follow_up_question": "면담은 어땠어요?", "private": False}
            return ndjson(said(json.dumps({"notes": [note]})), END)
        return ndjson(said("괜찮"), said("아요"), END)

    events = send(client_for(store, ollama(handler)), "내일 면담이에요")
    assert [e["type"] for e in events] == ["text", "text", "done", "notes"]
    assert store.messages()[-1]["text"] == "괜찮아요"
    assert events[2]["text"] == "괜찮아요" and events[2]["sources"] == []
    note = store.notes()[0]
    assert note["text"] == f"{TODAY.month}월 {TODAY.day}일: 면담 예정"
    assert note["follow_up_on"] == (TODAY + timedelta(days=1)).isoformat()
    assert "괜찮아요" not in json.dumps(bodies[1], ensure_ascii=False)  # AI의 말은 기억 재료가 아니다
    assert bodies[0]["messages"][0]["role"] == "system"


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (httpx.ConnectError("x"), "꺼져"),
        (httpx.ReadTimeout("x"), "오래"),
        (httpx.Response(404, json={"error": "not found"}), "ollama pull test-model"),
        (httpx.Response(500), "500"),
        (ndjson(said("반"), {"error": "boom"}), "문제"),
        (ndjson(said("반"), said("", done=True, done_reason="length")), "끊겼"),
        (ndjson(said("반")), "끊겼"),
    ],
)
def test_ollama_failures_are_readable_and_not_saved(store, response, expected):
    def handler(req):
        if isinstance(response, Exception):
            raise response
        return response

    event = send(client_for(store, ollama(handler)), "안녕")[-1]
    assert event["type"] == "error" and expected in event["message"]
    assert store.messages() == []


def test_rewrite_rejects_malformed_output(store):
    c = client_for(store, ollama(lambda req: ndjson(said('{"soft": "a"}'), END)))
    assert c.post("/api/rewrite", json={"to": "팀장님", "text": "못해요"}).status_code == 502


def test_cloud_models_are_refused():
    with pytest.raises(ValueError):
        Ollama("gemma4:cloud")


def test_long_history_is_trimmed():
    old = {"role": "user", "text": "가" * 7000}
    new = {"role": "user", "text": "나" * 2000}
    assert [m["content"][0] for m in history_for_api([old, new])] == ["나"]


@pytest.mark.parametrize(("text", "number"), [
    ("그냥 사라지고 싶어요", "109"),
    ("선배가 자꾸 어깨를 만지고 외모 얘기를 해요", "1350"),
    ("월급이 두 달째 안 들어와요", "1350"),
    ("부장님이 폭언을 해요", "1350"),
    ("월급을 아직 못 받았어요", "1350"),
])
def test_help_is_added_and_story_is_not_remembered(store, text, number):
    c = client_for(store)
    assert number in "".join(e.get("text", "") for e in send(c, text + " 발표"))
    assert number in store.messages()[-1]["text"]
    assert store.notes() == []


def test_help_is_not_repeated():
    assert safety.missing_help("crisis", "109에 전화해보세요") == ""


@pytest.mark.parametrize("text", [
    "배고파 죽겠어요", "일이 많아서 죽겠네요", "자료를 손보고 있어요", "월급날이에요", "발표가 걱정돼요",
])
def test_everyday_talk_is_not_flagged(text):
    assert safety.concern(text) is None and not safety.too_private(text)


def test_careful_tone_continues_after_crisis(store):
    seen = []

    class Spy(Demo):
        async def chat(self, system, messages):
            seen.append(system)
            yield "네"

    c = client_for(store, Spy())
    send(c, "죽고 싶어요")
    send(c, "네")
    assert safety.INSTRUCTIONS["crisis"] in seen[1]


def test_model_output_drops_empty_and_private_notes(store):
    base = {"event_on": None, "follow_up_question": None}
    notes = [{"text": "", "private": False, **base}, {"text": "가족 일로 힘듦", "private": True, **base},
             {"text": "우울증 약을 먹음", "private": False, **base},
             {"text": "면담 예정", "private": False, **base}]

    def handler(req):
        if "format" in json.loads(req.content):
            return ndjson(said(json.dumps({"notes": notes})), END)
        return ndjson(said("네"), END)

    send(client_for(store, ollama(handler)), "안녕")
    assert [n["text"] for n in store.notes()] == ["면담 예정"]


def test_calendar_and_past_follow_up(store):
    table = prompts.calendar(date(2026, 12, 29))
    assert "다음 주 월요일: 2027-01-04" in table and "내일, 이번 주 수요일: 2026-12-30" in table

    def handler(req):
        if "format" in json.loads(req.content):
            note = {"text": "면담", "event_on": "2020-01-01", "private": False,
                    "follow_up_question": "어땠어요?"}
            return ndjson(said(json.dumps({"notes": [note]})), END)
        return ndjson(said("네"), END)

    send(client_for(store, ollama(handler)), "안녕")
    assert store.notes()[0]["follow_up_on"] == (TODAY + timedelta(days=1)).isoformat()


def test_sources_come_with_the_original_text(store):
    law = originals()["근로기준법 제60조(연차 유급휴가)"]
    answer = "15일이에요."
    store.add_messages(("user", "연차는요?\n\n출처: 내 생각"), ("assistant", answer + source_line([law], [1])),
                       ("assistant", answer + f"\n\n출처: {law.cite}, 시행일: 2020-01-01"),
                       ("assistant", answer + "\n\n출처: 동료"))
    asked, now, old, other = client_for(store).get("/api/state").json()["messages"]
    assert asked["text"].endswith("내 생각") and other["text"].endswith("동료")
    assert asked["sources"] == other["sources"] == []
    assert now["text"] == old["text"] == answer
    assert now["sources"] == [{"cite": law.cite, "version": law.version, "text": law.text, "url": law.url}]
    # 답한 뒤에 법이 바뀌었으면 지금 조문을 그때의 근거처럼 보여주지 않는다
    assert old["sources"][0]["version"] == "시행일: 2020-01-01" and old["sources"][0]["text"] is None


def test_every_source_can_be_opened():
    for p in load():
        assert split_sources("답" + source_line([p, p], [1, 2])) == ("답", [(p.cite, p.version)] * 2)
        assert originals()[p.cite] == p


def test_conversation_is_read_ahead(store):
    seen = []

    class Watch(Demo):
        async def warm(self, system, messages):
            seen.append((system, messages))

    c = client_for(store, Watch())
    store.add_messages(("user", "안녕"), ("assistant", "반가워요"))
    assert c.post("/api/warm").json() == {"ok": True} and len(seen) == 2
    assert [m["content"] for m in seen[-1][1]] == ["안녕", "반가워요", "네"]
    send(c, "내일 발표가 걱정돼요")  # 새 기억이 생기면 바뀐 지시문으로 다시 읽어둔다
    assert len(seen) == 3 and store.notes()[0]["text"] in seen[-1][0]


def test_warm_failure_is_ignored(store):
    def handler(req):
        raise httpx.ConnectError("x")
    assert client_for(store, ollama(handler)).post("/api/warm").status_code == 200
