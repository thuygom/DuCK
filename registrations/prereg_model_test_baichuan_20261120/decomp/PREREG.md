# 사전등록: Decomp Test 교착 지점, 검토 모델만 바꾼 반복 — Baichuan-M2-32B (2026-11-20)

공개용 편집본 · [원문 파일](../../README.md)

상태는 이 폴더의 MANIFEST.json에 있다(FROZEN_DESIGN → FROZEN). `finalize.sh`가 Test 정답을 한 번 읽는다. 그 전의 모든 단계는 정답 없이 한다.

## 목적
27B로 평가한 교착 해결자(본문 주 결과)를 **검토 모델만 바꾸어** 같은 Test 지점에서 다시 실행한다. 설계는 바꾸지 않는다.
묻는 것은 두 가지다. 다른 모델에서도 해결자가 원 예측보다 높은가. 27B와 차이가 있는가.
개발 분할(Train)은 원 모델을 학습한 분할이어서 근거로 쓰기에 약하므로 Test에서 확인한다.

## 대상
- 지점: 27B 등록(`prereg_decomp_three_arm_think_20261116`)과 같은 Test 지점 **1,237개(428명)**. 단위는 C1–C5가 성립한 시간별 예측행이다. 누락·무효 출력은 원 예측을 유지하고 분모에 남긴다.
- 같은 Test 표본의 이전 채점은 3회다(자료 사용 표 #9, #12, #17). 이번 평가도 같은 표에 기록한다.
- 조건, 프롬프트, 출력 형식, 판정 규칙에는 27B 등록 때 확정한 파일을 그대로 사용한다(아래 “27B 등록과의 차이”).

## 팔
- **N** 원 예측 유지.
- **S** 교착 해결자, 검토 모델 = Baichuan-M2-32B (vLLM BF16 TP2, 요청당 32,768토큰·동시 8건, 사고 전환은 chat_template_kwargs thinking_mode on/off). 사고 과정 출력 켬, temperature 0, 출력 상한 24,000토큰, 스트리밍 전송, JSON 스키마 강제.
- **S27** 같은 해결자의 27B 출력. 이미 동결된 출력을 다시 채점만 한다(새 호출 없음).
- 개발 분할(Train)에서 같은 프롬프트로 먼저 실행해 구조화 출력과 사고 설정이 정상임을 확인한 뒤에만 이 등록을 동결한다(`gpu_queue/prepared_models/run_baichuan.sh`).

## 채점과 판정
- 지표: 결정 정확도(확률 .5). 구간은 환자를 단위로 재표집한 95% 백분위 구간. 보고에서는 11 미만인 칸을 가린다.
- **주 대비 S − N**(100지점당): 하한 > 0이면 이득 확인, 상한 < 0이면 손해 확인, 그 밖은 차이 미확인.
- 보조 대비 **S − S27**(모델 간 차이): 하한 > 0이면 이 모델이 높음, 상한 < 0이면 27B가 높음, 그 밖은 차이 미확인. S27 − N은 27B 등록 결과의 재현 확인이다.
- 등록한 이차 분석 (`model_test_secondary.py`): AUROC와 그 차이의 구간, 민감도·특이도, 경보 수, 같은 경보 수의 원 예측이 잡은 사망.
- 결과는 부호와 무관하게 보고한다. 정답을 읽은 뒤에는 팔·지점·판정 기준을 바꾸지 않는다.

## 27B 등록과의 차이
- 바뀐 파일: `three_arm_20261115/prog_think.py`. `prog_think.py`는 11-19에 모델 전환과 스트리밍 전송 연결, 출력 폴더 꼬리표만 더했고 프롬프트·팔 정의는 그대로다(11-16 실행본 `three_arm_20261115/archive/prog_think_asrun_20261116.py`와의 차이가 그 줄뿐임을 확인).
- 더한 파일: `dkg_task_20261117/model_switch.py`, `model_test_20261120/baichuan_exec.py`(기존 고정 파일을 수정하지 않고 메모리에서 `baichuan-m2-32b` 모델 ID만 매핑), `model_test_20261120/model_test_secondary.py`, 이 폴더 위의 `run_arms.sh`.

## 실행 순서
1. `freeze_design.sh`: 이 과업 폴더를 FROZEN_DESIGN으로 동결(Test 호출 전).
2. `run_arms.sh`: 서버가 baichuan-m2-32b를 서빙하는지 확인 → S를 Test 1,237지점에 실행(정답 미사용) → 출력 수와 응답 모델 확인 → 출력 폴더 해시 동결(FROZEN).
3. `decomp/finalize.sh`(사용자 실행): 동결 확인 → `LABELS_OPENED_AT.txt` → 채점 → `RESULT_TEST.json`, `RESULT_TEST_SECONDARY.json`.
