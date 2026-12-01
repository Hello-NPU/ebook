# 11장 ESM-2 직접 컴파일 예제

공개 ESM-2의 PyTorch 모델을 입출력 래퍼로 감싸고 리벨리온 SDK로 컴파일한 뒤 Runtime으로 실행하는 교육용 최소 예제입니다.

## 검증 범위

- 2026-11-16~17의 성공 서버 코드 흐름을 2026-12-01에 정리한 새 예제입니다. 원본 실험 파일과 동일하지 않습니다.
- Python 문법 검사만 수행했습니다. 이 예제를 NPU에서 다시 실행하지 않았습니다.
- 전체 TAPE 평가, Ridge 학습, 논문의 결과 재현, 속도·에너지 벤치마크를 수행하지 않습니다.
- ATOM RBLN-CA22, Python 3.12, torch 2.9.0+cpu, transformers 4.57.6, rebel-compiler 0.10.1을 기준으로 설명합니다. 내부 계산 정밀도는 미검증입니다.

## 준비

기존 SDK 가상환경을 사용합니다. 이 예제를 위해 공유 서버의 패키지나 드라이버를 업그레이드하지 않습니다.

1. 로컬 ESM-2 모델 디렉터리에 가중치와 config를 준비합니다. 실험의 650M revision은 `08e4846e537177426273712802403f7ba8261b6c`입니다.
2. NPZ 파일에 `input_ids`, `attention_mask`를 각각 int64 `[N, 256]`으로 준비합니다. N은 8 이상이어야 합니다. 입력 파일은 이 예제에서 생성하지 않습니다.
3. `rbln-stat -j`, `free -h`, `df -h .`로 장치 사용 상태와 RAM·디스크를 확인합니다. 다른 사용자의 컨텍스트가 있으면 예제는 중단합니다. 확인 이후에도 다른 작업이 시작될 수 있으므로 사용 일정을 조정합니다.

## 실행

`esm2_compile_example.py`

```bash
python esm2_compile_example.py \
  --model-dir /home/<user>/models/esm2-650m \
  --inputs /home/<user>/inputs/common-test-32.npz \
  --output-dir /home/<user>/results/esm2-example-new-run \
  --batch 8 --length 256
```

경로는 실제 환경에 맞춥니다. 기존 출력 디렉터리는 덮어쓰지 않습니다.

## 처리 과정과 산출물

1. CPU FP32 모델을 로드하고 동일 입력으로 한 번 실행합니다. 고정 길이의 rotary 위치 테이블 준비와 CPU 기준 출력에 사용합니다.
2. `[8, 256]` int64 입력 둘을 지정하고 `model_trace_method="jittrace"`로 컴파일합니다.
3. `model.rbln`을 저장하고 `rebel.Runtime(..., tensor_type="pt")`으로 서로 같은 입력을 두 번 실행합니다.
4. shape·NaN/Inf·반복 출력 일치와 CPU 대비 hidden 오차를 `summary.json`에 기록합니다. 입력·코드·산출물 SHA256도 포함합니다.

예제의 오차 계산은 attention mask를 사용하므로 특수 토큰을 포함합니다. 원본 실험의 잔기 전용 오차와 같은 값으로 비교하면 안 됩니다. 반복 출력 일치나 작은 오차만으로 품질 동등성을 판정하지 않습니다.

## 원본 실험 코드와의 구분

실제 실험 코드 묶음은 GPU/NPU별 스크립트와 `code-index.csv`에 원본 출처·SHA256·검증 수준을 기록해 별도 보관합니다. 원본에는 서버 절대 경로와 과거 실행 디렉터리 의존성이 있으므로 이 예제로 전체 재현을 대체하지 않습니다. 가중치·데이터·Ridge pickle·컴파일 산출물은 이 저장소에 넣지 않습니다.

## 참고

- [RBLN SDK 0.10.1 Python API](https://docs.rbln.ai/v0.10.1/software/api/python/python_api.html)
- [Transformers 4.57.6 ESM 구현](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/esm/modeling_esm.py)
