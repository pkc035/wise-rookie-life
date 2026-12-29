import json
import logging
import os
from datetime import date
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

import prompts
import safety
from llm import MODEL, Demo, LLMError, Ollama
from store import Store

ROOT = Path(__file__).parent
HISTORY = 40  # AI에게 보내는 최근 메시지 수
HISTORY_CHARS = 8000  # 모델의 문맥 길이를 넘기지 않게 하는 글자 수 한도
log = logging.getLogger("yeopjari")


class ProfileIn(BaseModel):
    nickname: str = Field(min_length=1, max_length=20)
    job: str = Field(default="", max_length=50)
    start_date: date
    memory_on: bool = True


class ChatIn(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


class RewriteIn(BaseModel):
    to: str = Field(min_length=1, max_length=30)
    text: str = Field(min_length=1, max_length=2000)


def history_for_api(messages: list[dict]) -> list[dict]:
    out, size = [], 0
    for m in reversed(messages):
        size += len(m["text"])
        if size > HISTORY_CHARS:
            break
        out.insert(0, {"role": m["role"], "content": m["text"]})
    if out and out[0]["role"] == "assistant":  # 첫 메시지는 user여야 한다
        out.insert(0, {"role": "user", "content": "(대화를 이어가요)"})
    return out


def create_app(store: Store, llm) -> FastAPI:
    app = FastAPI(title="옆자리")
    # 다른 사이트가 이 로컬 서버를 읽지 못하게 한다
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
    )

    def need_profile() -> dict:
        profile = store.profile()
        if not profile:
            raise HTTPException(409, "먼저 자기소개를 해주세요.")
        return profile

    @app.get("/")
    def index():
        return FileResponse(ROOT / "static" / "index.html")

    @app.get("/api/state")
    def state():
        return {"demo": llm.demo, "profile": store.profile(),
                "messages": store.messages(), "notes": store.notes()}

    @app.put("/api/profile")
    def save_profile(body: ProfileIn):
        nickname = body.nickname.strip()
        if not nickname:
            raise HTTPException(422, "이름을 적어주세요.")
        store.save_profile(nickname, body.job.strip(), body.start_date, body.memory_on)
        return store.profile()

    @app.post("/api/greet")
    def greet():
        """하루 첫 방문에 먼저 말을 건다. AI를 부르지 않으므로 비용이 없다."""
        profile, today = need_profile(), date.today()
        if store.claim_greeting(today):
            due = store.take_due_note(today) if profile["memory_on"] else None
            store.add_messages(("assistant", prompts.greeting(profile, due, today)))
        return {"messages": store.messages()}

    @app.post("/api/chat")
    def chat(body: ChatIn):
        profile, text, today = need_profile(), body.text.strip(), date.today()
        if not text:
            raise HTTPException(422, "내용을 적어주세요.")
        notes = store.notes()
        past = store.messages(HISTORY)
        messages = history_for_api(past) + [{"role": "user", "content": text}]
        kind = safety.concern(text)
        # 무거운 이야기 뒤의 짧은 대답에도 조심스러운 태도를 이어간다
        recent = [m["text"] for m in past if m["role"] == "user"][-2:]
        mood = kind or safety.concern("\n".join(recent))
        system = safety.INSTRUCTIONS.get(mood) or prompts.chat_system(profile, notes, today)

        def line(**data) -> str:
            return json.dumps(data, ensure_ascii=False) + "\n"

        async def run():
            parts = []
            try:
                async for piece in llm.chat(system, messages):
                    parts.append(piece)
                    yield line(type="text", text=piece)
            except LLMError as e:
                yield line(type="error", message=str(e))
                return
            reply = "".join(parts).strip()
            if not reply:
                yield line(type="error", message="빈 답변이 왔어요. 다시 보내주세요.")
                return
            if help_text := safety.missing_help(kind, reply):
                reply += help_text
                yield line(type="text", text=help_text)
            if not store.profile():  # 답을 쓰는 사이 전체 삭제됐으면 남기지 않는다
                return
            store.add_messages(("user", text), ("assistant", reply))
            yield line(type="done")

            if not profile["memory_on"] or safety.too_private(text):
                return
            try:
                found = await llm.extract(text, notes, today)
            except LLMError as e:
                log.warning("기억 정리 실패: %s", e)
                yield line(type="memory_error")
                return
            # 답을 기다리는 사이 기억을 껐거나 전체 삭제했을 수 있다
            current = store.profile()
            if found and current and current["memory_on"]:
                for n in found:
                    store.add_note(n.text, n.follow_up_on, n.follow_up_question)
                yield line(type="notes", added=[n.text for n in found], notes=store.notes())

        return StreamingResponse(run(), media_type="application/x-ndjson")

    @app.post("/api/rewrite")
    async def rewrite(body: RewriteIn):
        try:
            return await llm.rewrite(body.to, body.text)
        except LLMError as e:
            raise HTTPException(502, str(e)) from e

    @app.delete("/api/notes/{note_id}")
    def delete_note(note_id: int):
        store.delete_note(note_id)
        return {"notes": store.notes()}

    @app.delete("/api/everything")
    def wipe():
        store.wipe()
        return {"ok": True}

    return app


def main_app() -> FastAPI:
    demo = os.environ.get("YEOPJARI_DEMO") == "1"
    # 데모 대화가 진짜 기록과 섞이지 않게 파일을 나눈다
    return create_app(Store(ROOT / "data" / ("demo.db" if demo else "yeopjari.db")),
                      Demo() if demo else Ollama(os.environ.get("YEOPJARI_MODEL", MODEL)))
