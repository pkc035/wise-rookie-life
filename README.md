# 옆자리

회사에 막 들어온 사람을 챙겨주는 옆자리 선배 AI입니다. 어느 회사에 다니든 쓸 수 있는 개인 프로젝트입니다.

- **대화:** 애매한 지시 해석, 말 꺼내는 법, 힘든 날 이야기
- **안부:** 들은 일정을 기억했다가 나중에 앱을 열면 "발표는 어땠어요?" 하고 먼저 묻습니다. 입사 첫날, 1주, 1개월, 3개월 무렵에도 말을 겁니다.
- **말투 바꾸기:** 속마음을 회사에서 보낼 수 있는 말 세 가지로 바꿉니다.

AI는 [Ollama](https://ollama.com)로 내 컴퓨터에서 돌립니다. 무료이고 대화가 밖으로 나가지 않습니다.

## 실행

[uv](https://docs.astral.sh/uv/)와 Ollama가 필요합니다. 기본 모델 `gemma4:12b`는 약 8GB이고, 메모리는 16GB 이상을 권합니다.

```bash
brew install ollama
ollama serve              # 켜둔 채로 다른 터미널에서 계속
ollama pull gemma4:12b
uv run uvicorn app:main_app --factory --port 8010
```

http://localhost:8010 을 엽니다. 다른 모델은 `YEOPJARI_MODEL=gemma4:e4b`처럼 고릅니다.

화면만 볼 때는 가짜 답변이 나오는 데모 모드를 씁니다. Ollama가 없어도 됩니다.

```bash
YEOPJARI_DEMO=1 uv run uvicorn app:main_app --factory --port 8010
```

메모리는 9~10GB에서 시작해 대화가 길어질수록 늘어납니다. 5분 동안 쓰지 않으면 비워지고, 바로 비우려면 `ollama stop gemma4:12b`를 실행합니다. 비운 뒤 첫 답변은 몇 초 더 걸립니다.

기억이 켜져 있으면 메시지 하나에 AI를 두 번(답변, 기억 정리) 부릅니다.

## 무거운 이야기

자해, 괴롭힘, 성희롱, 임금 문제로 보이는 낱말이 있으면(`safety.py`) 전용 지시문으로 답하고, 상담 전화번호가 빠졌으면 코드가 덧붙입니다. 이런 이야기와 건강 이야기는 기억하지 않습니다. 낱말 검사라서 돌려 말한 표현은 놓칠 수 있고, 전문 상담을 대신하지 않습니다.

## 개인정보

- 대화와 기억은 `data/`의 SQLite 파일에만 저장하고, 화면에서 지울 수 있습니다. 파일은 암호화하지 않습니다.
- 대화를 외부 서버로 보내는 Ollama의 cloud 모델은 막아두었습니다.
- 로그인이 없는 1인용입니다. 그대로 인터넷에 공개하지 마세요.

## 테스트

```bash
uv run pytest                                # AI 없이 동작 확인
uv run python scripts/try_model.py chat      # 실제 모델의 답을 눈으로 확인 (memory, rewrite도 가능)
```
