# LangSmith 공개 추적 링크

- 프로젝트: `purchase-timing-agent` · 모델: `claude-sonnet-5-5` · 만든 날: 2026-12-09
- 시나리오(또는 붙여 넣은 문구) 하나가 최상위 추적 하나입니다. 그 아래에 이벤트마다 Deep Agents 호출 · 도구 호출 · 승인 재개가 이어집니다. 관문에서 끝난 이벤트(침묵 · 보류 · 기록)는 모델을 부르지 않아 추적에 모델 호출이 없습니다.
- 공개 전에 추적 안 모든 실행의 입력 · 출력 · 메타데이터에서 비밀값 · 이메일 · 홈 경로 · 사용자 이름을 찾아 0건인 것만 공개했습니다(`scripts/langsmith_runs.py share`). 자료는 모두 합성입니다.
- 「무인증 HTTP」는 로그인 없이 공개 API(`/api/v1/public/<token>/run`)를 부른 응답 코드입니다.

| 이름 | 최종 행동 | 공개 링크 | 검사한 실행 수 | 확인 |
|---|---|---|---|---|
| `01_action` | 행동 | https://smith.langchain.com/public/11f864b1-ecbc-4dbb-a0f5-d1a767d5b165/r | 95 | 공개 API 무인증 HTTP 200 |
| `13_one_week` | 행동 · 가족 답장 · 침묵 · 결제 안내 · 마감 리마인더 · 구매 기록 · 침묵 | https://smith.langchain.com/public/62acb399-5151-400d-8375-b7e53a5476de/r | 235 | 공개 API 무인증 HTTP 200 |
| `14_user_cancels` | 행동 · 가족 답장 · 취소 기록 · 침묵 · 침묵 · 침묵 · 침묵 | https://smith.langchain.com/public/ae27e19f-e7a1-411b-b3c5-e69f14bfc1da/r | 146 | 공개 API 무인증 HTTP 200 |
| `ingest_20261208T0900` | 행동 | https://smith.langchain.com/public/a2bd50d0-9c29-486c-b4aa-ea2c4740c2b9/r | 96 | 공개 API 무인증 HTTP 200 |
