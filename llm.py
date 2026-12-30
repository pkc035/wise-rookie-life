"""로컬 Ollama 호출. ROOKIE_DEMO=1이면 정해진 가짜 응답을 준다."""

import asyncio
import json
import os
import re
from collections.abc import AsyncIterator
from datetime import date, timedelta
from typing import Literal

import httpx
from pydantic import BaseModel, ValidationError

import prompts
import safety

MODEL = "gemma4:12b"
EMBED_MODEL = "bge-m3"  # 뜻이 비슷한 글을 찾는 검색용 모델
URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")  # Docker에서는 컨테이너 밖의 Ollama를 가리킨다
OPTIONS = {"num_ctx": 16384, "num_predict": 2048}


class LLMError(Exception):
    """화면에 그대로 보여줄 수 있는 오류."""


class Note(BaseModel):
    text: str
    follow_up_on: date | None
    follow_up_question: str | None


class Found(BaseModel):
    """모델이 채우는 형식. 안부를 물을 날짜는 코드가 계산한다."""

    text: str
    event_on: date | None
    follow_up_question: str | None
    private: bool


class Notes(BaseModel):
    notes: list[Found]


class Topic(BaseModel):
    kind: Literal["law", "company", "talk"]
    legal_words: str


class Rewrite(BaseModel):
    soft: str
    clear: str
    short: str
    tip: str


class Ollama:
    """이 컴퓨터에서 도는 모델. 대화가 밖으로 나가지 않는다."""

    demo = False

    def __init__(self, model: str = MODEL, transport: httpx.AsyncBaseTransport | None = None):
        if model.endswith("cloud"):  # Ollama의 cloud 모델은 대화를 외부 서버로 보낸다
            raise ValueError("cloud 모델은 대화를 외부로 보내므로 쓸 수 없어요.")
        self.model = model
        self._client = httpx.AsyncClient(
            base_url=URL,
            transport=transport,
            trust_env=False,  # 프록시 설정이 있어도 로컬로 바로 보낸다
            timeout=httpx.Timeout(300, connect=5),  # 처음에는 모델을 올리느라 오래 걸린다
        )

    async def _stream(self, system: str, messages: list[dict], **extra) -> AsyncIterator[str]:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "stream": True,
            "think": False,
            "keep_alive": "5m",  # 쓰는 동안 캐시가 계속 커져서, 쉬면 바로 비운다
            "options": OPTIONS,
            **extra,
        }
        reason = None
        try:
            async with self._client.stream("POST", "/api/chat", json=body) as res:
                if res.status_code == 404:
                    raise LLMError(f"모델이 없어요. 터미널에서 ollama pull {self.model} 을 실행해주세요.")
                if res.status_code != 200:
                    raise LLMError(f"Ollama가 요청을 처리하지 못했어요. (오류 {res.status_code})")
                async for raw in res.aiter_lines():
                    if not raw:
                        continue
                    data = json.loads(raw)
                    if "error" in data:
                        raise LLMError("답변을 만들다가 Ollama에 문제가 생겼어요. 다시 보내주세요.")
                    if text := data.get("message", {}).get("content"):
                        yield text
                    if data.get("done"):
                        reason = data.get("done_reason")
        except httpx.ConnectError as e:
            raise LLMError("Ollama가 꺼져 있어요. 터미널에서 ollama serve 를 실행해주세요.") from e
        except httpx.TimeoutException as e:
            raise LLMError("답변이 너무 오래 걸려요. 잠시 뒤에 다시 보내주세요.") from e
        except (httpx.HTTPError, json.JSONDecodeError) as e:
            raise LLMError("Ollama와 연결이 끊겼어요. 다시 보내주세요.") from e
        if reason != "stop":
            raise LLMError("답변이 중간에 끊겼어요. 다시 보내주세요.")

    def chat(self, system: str, messages: list[dict]) -> AsyncIterator[str]:
        return self._stream(system, messages)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """글마다 뜻을 나타내는 숫자 목록을 만든다. 뜻이 비슷하면 숫자도 비슷하다."""
        out = []
        try:
            for i in range(0, len(texts), 32):
                res = await self._client.post("/api/embed", json={"model": EMBED_MODEL, "input": texts[i:i + 32]})
                if res.status_code == 404:
                    raise LLMError(f"검색용 모델이 없어요. 터미널에서 ollama pull {EMBED_MODEL} 을 실행해주세요.")
                out += res.raise_for_status().json()["embeddings"]
        except httpx.ConnectError as e:
            raise LLMError("Ollama가 꺼져 있어요. 터미널에서 ollama serve 를 실행해주세요.") from e
        except (httpx.HTTPError, ValueError, KeyError) as e:
            raise LLMError("근거를 찾다가 Ollama에 문제가 생겼어요. 다시 보내주세요.") from e
        return out

    async def warm(self, system: str, messages: list[dict]):
        """답하기 전에 지시문과 지난 대화를 미리 읽혀둔다. 다음 답은 새 메시지만 읽으면 된다."""
        body = {"model": self.model, "messages": [{"role": "system", "content": system}, *messages],
                "stream": False, "think": False, "keep_alive": "5m", "options": OPTIONS | {"num_predict": 1}}
        try:
            await self._client.post("/api/chat", json=body)
        except httpx.HTTPError:
            pass  # 준비하지 못해도 답할 수 있다

    async def _parse(self, system: str, content: str, shape: type[BaseModel], **options):
        messages = [{"role": "user", "content": content}]
        parts = [t async for t in self._stream(system, messages, options=OPTIONS | options, format=shape.model_json_schema())]
        try:
            return shape.model_validate_json("".join(parts))
        except ValidationError as e:
            raise LLMError("답변 형식이 맞지 않았어요. 다시 시도해주세요.") from e

    async def sort(self, text: str, past: list[dict]) -> Topic:
        """어떤 이야기인지 나누고, 법 질문이면 검색할 말을 고른다."""
        before = "\n".join(f"{'신입' if m['role'] == 'user' else '선배'}: {m['content'][:300]}" for m in past)
        content = (f"앞 대화 (참고용)\n{before}\n\n" if before else "") + f"마지막 메시지\n{text}"
        return await self._parse(prompts.SORT_SYSTEM, content, Topic, temperature=0, num_predict=200)  # 같은 질문은 늘 같은 근거를 찾게

    async def extract(self, text: str, known: list[dict], today: date) -> list[Note]:
        """사용자가 쓴 말만 본다. AI의 답을 같이 주면 조언을 사실로 기억한다."""
        found = await self._parse(prompts.memory_system(known, today), text, Notes,
                                  num_predict=300)  # 가끔 끝없이 써서 다음 답까지 1분 가까이 막았다
        out = []
        for n in found.notes:
            if not n.text.strip() or n.private or safety.too_private(n.text):
                continue
            ask_on = max(n.event_on or today, today) + timedelta(days=1)
            question = n.follow_up_question or None
            # 나중에 읽으면 뜻이 달라지는 말은 뺀다
            text_with_day = re.sub(r"(오늘|내일|모레)(까지|에)?\s+", "", n.text.strip())
            if n.event_on and n.event_on >= today:
                text_with_day = f"{n.event_on.month}월 {n.event_on.day}일: {text_with_day}"
            out.append(Note(text=text_with_day, follow_up_on=ask_on if question else None,
                            follow_up_question=question))
        return out[:1]

    async def rewrite(self, to: str, text: str) -> Rewrite:
        content = f"받는 사람: {to}\n하고 싶은 말:\n{text}"
        return await self._parse(prompts.REWRITE_SYSTEM, content, Rewrite)


class Demo:
    """입력과 상관없이 정해진 답을 준다. 화면 확인과 테스트용."""

    demo = True

    async def chat(self, system, messages):
        reply = (
            "(데모 응답) 그 말 들으면 언제까지 해야 하는지 헷갈리죠. "
            "이렇게 물어보면 깔끔해요.\n\n"
            "\"확인했습니다! 내일 오전까지 봐도 괜찮을까요?\""
        )
        for word in reply.split(" "):
            await asyncio.sleep(0.02)
            yield word + " "

    async def warm(self, system, messages):
        pass

    async def sort(self, text, past):
        return Topic(kind="talk", legal_words="")

    async def extract(self, text, known, today):
        if "발표" not in text or known:
            return []
        return [Note(text="(데모) 발표를 앞두고 걱정하고 있음", follow_up_on=today,
                     follow_up_question="걱정하던 발표는 어땠어요?")]

    async def rewrite(self, to, text):
        return Rewrite(
            soft="(데모) 이번 주는 일정이 조금 빠듯한데, [날짜]까지 드려도 괜찮을까요?",
            clear="(데모) 이번 주에는 어렵습니다. [날짜]까지 전달드리겠습니다.",
            short="(데모) [날짜]까지 드려도 될까요?",
            tip="어렵다는 말에 가능한 날짜를 붙이면 거절이 아니라 조율로 들려요.",
        )
