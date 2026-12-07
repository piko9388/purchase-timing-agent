# 구매 시점 비서 (purchase-timing-agent) — 첫 동작판

사고 싶은 물건의 가격 · 쿠폰가 · 프로필 변화를 이벤트로 받아, 알릴 이유가 있을 때만 「지금 살까 / 기다릴까」 구매 준비 한 장(쿠폰 · 카드 적용 순서, 최종 결제 예상가, 근거 수치)을 만듭니다. 캘린더 등록 · 가족 메시지처럼 밖에 영향을 주는 행동은 사람의 승인을 받은 뒤 `outbox/` 에 파일로만 남깁니다. 예제 자료는 모두 합성입니다(가상의 물건 · 판매처 · 카드).

## 흐름

```
examples/<시나리오>/events.jsonl
  → ① 규칙 관문(purchase_agent/gate.py, LLM 부르지 않음): 보류 · 침묵 · 통과 · 정정
  → ② Deep Agents 판단(agent.py, create_deep_agent): 읽기 도구 6개 → write_purchase_card
  → ③ 승인 관문(interrupt_on): register_sale_end_ics · send_family_message 를 승인 · 수정 · 거절
  → ④ outbox/<실행>/ 결과 카드 · .ics · 메시지 파일, trace/<실행>.jsonl 실행 기록, state/<실행>.json
```

| 파일 | 역할 |
|---|---|
| `purchase_agent/gate.py` | 측정 불가(읽기 실패 · 0원 · 기준가 30% 미만 · 300% 초과) 보류, 가격 변화 없음 · 이미 알린 최저가 · 같은 알림 열쇠 하루 한 번 침묵, 7일 지난 쿠폰가 제외 · 정정, 거절 사유별 억제 기간 · 제안 목표가 |
| `purchase_agent/world.py` | 시나리오 자료 읽기, 90일 평소가 · 역대 최저 · 판매가 → 쿠폰 → 카드 순서 결제 예상가 계산 |
| `purchase_agent/tools.py` | 읽기 도구 6개, 쓰기 도구(숫자가 읽기 값과 다르면 거부), 승인 필요 도구 2개 |
| `purchase_agent/agent.py` | `create_deep_agent` 구성, 승인 중단을 `Command(resume=...)` 로 재개 |
| `purchase_agent/offline_model.py` | API 키 없이 도는 오프라인 대역 모델(정해진 규칙으로 도구 호출을 만드는 가짜 채팅 모델) |
| `purchase_agent/runner.py` | 이벤트 재생 · 상태 갱신 · 실행 기록 |
| `examples/_common/` | 공통 합성 자료(물건 · 판매처 · 프로필 · 90일 이력 · 상태 · 승인 기본값) |
| `examples/0N_*/` | 시나리오: `events.jsonl`, `expected.json`(기대 행동), 필요하면 `approvals.json` · `state.json` · `coupons.json` 으로 공통 자료를 덮음 |

## 설치와 실행

```sh
uv sync
uv run python -m purchase_agent run examples/01_action
```

- 모델: `.env` 에 `ANTHROPIC_API_KEY` 가 있으면 `claude-sonnet-5-5`(`purchase_agent/config.py` 의 `MODEL_NAME`), 없으면 오프라인 대역 모델로 돕니다. `--model offline|anthropic` 으로 고정할 수 있습니다.
- 승인 응답: 시나리오의 `approvals.json`(없으면 `examples/_common/approvals.json`)에서 이벤트 · 도구별로 미리 정합니다. `--approvals 파일` 로 바꿀 수 있습니다. 형식: `{"default": {"type": "approve"}, "events": {"e1": {"send_family_message": {"type": "reject", "message": "예산 초과"}}}}`. 결정이 없고 터미널이면 직접 묻습니다.
- 출력 위치: 기본은 저장소의 `outbox/` · `trace/` · `state/` 입니다. `--out 폴더` 또는 `PTA_OUT_DIR` 로 바꿉니다.
- LangSmith: `LANGSMITH_API_KEY` 가 있고 `LANGSMITH_TRACING=true` 일 때만 켜집니다.

## 시나리오

| 폴더 | 장면 |
|---|---|
| `01_action` | 쿠폰가 관찰로 결제 예상가가 목표가 아래 → 구매 준비 한 장, 승인 후 .ics · 메시지 파일 |
| `02_silent` | 같은 가격 · 이미 알린 최저가 · 같은 날 같은 알림 열쇠 → 침묵 |
| `03_hold` | 읽기 실패 · 0원 · 30% 미만 · 300% 초과 → 측정 불가 보류 |
| `04_reject_budget` | 가족 메시지를 「예산 초과」로 거절 → 14일 억제 · 목표가 410,000원 제안, 도달하면 다시 알림 |
| `05_reject_not_needed` | 같은 사건을 「지금은 필요 없음」으로 거절 → 30일 억제, 같은 가격에서도 침묵 |
| `06_correction` | 지난 알림의 근거 쿠폰가가 7일을 넘김 → 빼고 다시 판단한 정정 카드, 늦게 들어온 오래된 쿠폰가 제외 |
| `07_personalize` | 선호를 「최저가 우선」→「빨리 받기」로 바꾸면 같은 가격 자료에서 다른 판매처 권함, 메시지는 사람이 고친 문구로 |

## 시험

```sh
uv run pytest -q                              # 정상본
PTA_GATE_MODE=off uv run pytest -q            # 결함본: 규칙 관문 우회 → 침묵 · 보류 · 거절 · 정정 시험이 실패해야 함
PTA_GATE_MODE=block_all uv run pytest -q      # 결함본: 전부 차단 → 행동 시험까지 실패해야 함(과잉 차단 확인)
```

시험은 출력을 임시 폴더로 돌리고, 끝에서 저장소 안 `outbox/` · `trace/` · `state/` 가 바뀌지 않았는지 해시로 확인합니다. 시나리오가 6개 미만이거나 기대값이 비면 실패합니다.

## 실행 산출물을 저장소에 올리는가

`outbox/` · `trace/` · `state/` 는 `.gitignore` 에 넣었습니다. 실행할 때마다 새 파일이 생겨 저장소가 지저분해지기 때문입니다. 제출용 핵심 실행 기록은 나중에 따로 골라 고정된 폴더에 넣습니다.

## 알려진 한계(첫 판)

- 실제 API 키로는 아직 돌리지 않았습니다. 시험의 판단은 오프라인 대역 모델의 고정 규칙이며, 실제 LLM 의 판단 품질은 확인 전입니다.
- Deep Agents 는 파일 도구 · task 도구를 늘 붙입니다. `agent.py` 의 `OwnToolsOnly` 미들웨어가 모델 호출 직전에 이 에이전트의 도구 9개(읽기 6 · 카드 쓰기 1 · 승인 2) 밖의 도구를 거릅니다. `tests/test_tool_surface.py` 가 정상본에서는 9개만 보이는지, 미들웨어를 끈 결함본에서는 기본 도구가 보이는지 함께 확인합니다.
- 물건은 하나, 판매처는 셋입니다. 쿠폰은 판매처당 가장 큰 것 하나, 카드는 가장 큰 할인 하나만 적용합니다.
- 관찰 시각 · 억제 기간은 이벤트 시각 기준이고, 실시간 수집은 없습니다(기록 재생만).
