# 사전등록: Decomp SCC 지점의 native 출발 SCC 해결자 대 ostrich, Test (2026-11-15 아침)

공개용 편집본 · [원문 파일](../README.md)

상태: 설계 동결(FROZEN_DESIGN) → Test 입력에 LLM 실행(정답 없음) → 출력 동결(FROZEN) → `finalize.sh` 한 번으로 정답 개방.

## 질문
순환(교착)이 닫힌 SCC 지점에서만 SCC를 호출해 해결하면, 교착을 보고도 머리를 모래에 묻는 ostrich(native 유지)보다 나은가? (사용자 기준 11-11·11-15: 비교 대상 = ostrich)

## 고정한 시스템 (as-run 이름: "Decomp SCC 해결자 n1, Qwen3.8-27B atdev")
- `runtime/medmod_three_tasks_20261113/scc_native.py` (VERSION n1): 순환 C1–C5(`scc_points.py`, 임상 지식으로 고정한 간선)와 순환별 Evidence Need(`scc_en.py`, cutoff 전 기록)를 주고, native 추정을 출발점으로 환자 전체 사망 확률을 답함. "순환 근거가 그림을 바꾸지 않으면 native 추정 유지". 1차 LLM 판단 없음, Train 정답 기반 이웃 정보 없음.
- 모델 Qwen3.8-27B atdev, temperature 0, 사고 끔, 동시 12. 판정 .5.
- 개발: Valid 977지점에서 한 번 실행·채점(이 설계로 반복 튜닝 없음).

## 대상
Decompensation Test, Trigger 통과 행 → Ledger 구간 표본(구간당 800, 입원당 구간별 3행 이하; `ledger_test_frame.py`, Ledger는 Train 전체로 학습한 모형을 Test에 점수만 매김, 정답 미사용) 3,950행 중 순환이 닫힌 SCC 지점 1,237개(환자 952명). 나머지 행은 native 그대로라 차이 0.

## 판정
- **주:** SCC − ostrich, SCC 지점 100개당 순교정, 환자 단위 부트스트랩 1,000회 95% 하한 > 0 → "확인".
- 보조(같은 수 뒤집기 문턱 T, native 점수만): SCC − T. 하한 > 0이면 "native 보정 이상의 몫" 확인, 아니면 그 주장은 하지 않음.
- 보조: Ledger 구간별, 순환별 맞힌 수, 고침/망침.

## 예측 (Valid 977지점)
| | Valid | Test 예측 |
|---|---|---|
| SCC − ostrich | +20.57 [13.96, 27.08] | +14 ~ +27 |
| SCC − T | +3.28 [−1.66, 7.85] | −2 ~ +8 |
| 0–5% 구간 | SCC 143 < ostrich 160 (손해) | 손해 반복 예상 |

## 평가 이력
11월 11일 v8 평가의 finalize 단계에서는 12시간 단위로 솎은 표본의 Decomp Test 표본을 채점했다. Ledger 구간별로 뽑은 표본의 첫 채점은 이번 등록에서 진행한다. 해결자 설계에는 Test 정보를 사용하지 않았다.
