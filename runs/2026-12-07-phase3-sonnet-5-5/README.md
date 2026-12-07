# 실제 모델 실행 기록 (2026-12-07, claude-sonnet-5-5)

- 코드: 커밋 20ba89d 의 `purchase_agent/` 그대로. 요약 파일의 `+dirty` 는 그때 `scripts/real_eval.py` 만 고친 상태였다는 뜻입니다(에이전트 코드 · 프롬프트 변경 없음, `prompt_sha256` 참고).
- 이벤트 시각은 재생용 합성 시계입니다. 실행 시각(`run_at`)과 다릅니다.
- 출력 경로는 `<out>` · `<repo>` · `~` 로 가렸습니다.
- 각 폴더: `trace.jsonl`(이벤트 한 줄씩), `outbox/`(카드 · .ics · 가족 메시지 · 가족 결정 파일, 실제 발송 없음).

## 대조 결과

| 파일 | 내용 | 결과 |
|---|---|---|
| `real_eval_summary.json` | 예제 10개 + 회귀 사례 35개를 실제 모델로 재생해 `expected.json` 과 대조 | 시나리오 45/45 · 이벤트 최종 행동 124/124 |
| `family_reply_holdout_real.json` | 대역 규칙을 만들 때 보지 않은 가족 답장 10문장, 칸별(결정 · 억제 종료일 · 제안가 · 필요한 날짜) 채점 | 실제 모델 10/10 |
| `family_reply_holdout_offline.json` | 같은 10문장, 오프라인 대역 규칙 | 4/10 |
| `family_reply_tuned_real.json` | 대역 규칙을 다듬는 데 쓴 13문장 | 실제 모델 13/13 |
| `family_reply_tuned_offline.json` | 같은 13문장, 대역 규칙(이 문장들에 맞춰 만든 규칙이라 비교 근거로 쓰지 않음) | 13/13 |

기대 범위는 사람이 문장 뜻을 보고 정했습니다(`scripts/reject_phrases.py`). 한 번 실행한 결과이며, 실제 모델은 실행마다 문장 · 선택이 달라질 수 있습니다.

## 핵심 실행 기록 (요건: 행동 · 침묵 · 보류 · 승인 거절)

| # | 종류 | 파일 · 줄 | 요지 |
|---|---|---|---|
| 1 | 행동 | `01_action/trace.jsonl` 1줄(e1) | 쿠폰 관찰 → 434,000원 지금 사기 카드, 캘린더 · 가족 메시지 사용자 승인 |
| 2 | 침묵 | `02_silent/trace.jsonl` 3줄(e3) | 이미 알린 최저가보다 낫지 않음, 모델 호출 없음 |
| 3 | 보류 | `03_hold/trace.jsonl` 2줄(e2) | 0원 자료 → 측정 불가, 모델 호출 없음 |
| 4 | 승인 거절 | `05_reject_not_needed/trace.jsonl` 1줄(e1) | 사용자가 가족 메시지 문구를 거절 → 모델이 문구를 고쳐 한 번 다시 요청 → 승인 |
| 5 | 가족 거절 → 억제 → 재알림 | `04_reject_budget/trace.jsonl` 2~4줄 | 「이번 달은 41만 원 이하로」 → 1월 1일까지 억제 · 제안가 410,000원 → 410,000원에서 재알림 |
| 6 | 정정 | `06_correction/trace.jsonl` 1줄(e1) | 지난 알림의 근거 쿠폰가를 7일 넘게 다시 확인하지 못함 → 빼고 다시 판단 |
| 7 | 조건부 동의 → 결제 안내 → 구매 | `10_conditional_consent/trace.jsonl` 2~7줄 | 「40만 원 밑이면 바로 사」 → 399,000원에서 가족에게 다시 묻지 않고 결제 안내 → 구매 기록 뒤 감시 멈춤 |

읽는 법: `jq -c '{id: .event.id, action: .final_action, outcome}' 01_action/trace.jsonl`
