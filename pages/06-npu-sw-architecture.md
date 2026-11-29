## 개요

모델 코드가 NPU에서 실행되기까지는 양자화된 가중치를 읽고, 계산 그래프를 변환하고, 하드웨어가 수행할 명령을 만드는 과정이 필요합니다. 이 장에서는 리벨리온(Rebellions) ATOM을 기준으로 소프트웨어 스택의 역할과 단계별 산출물을 살펴봅니다. 읽고 나면 양자화, 연산 융합, 타일링, 메모리 관리가 어느 계층에서 이루어지는지와 컴파일 시점의 계획이 실행 시점에 어떻게 수행되는지 설명할 수 있습니다. 하드웨어 구성 요소는 [02. NPU HW Architecture: AI 추론을 위한 전용 하드웨어](https://wikidocs.net/504043)에서, SDK 설치와 첫 실행은 [05. RBLN SDK 시작하기: Hello, NPU!](https://wikidocs.net/504046)에서 다룹니다.

> 이 장은 발표 자료의 기준인 ATOM(RBLN-CA22)과 RBLN SDK v0.12.0을 따릅니다. 패키지의 지원 범위와 API 동작은 이 버전을 기준으로 읽어야 합니다. 내부 IR과 명령 형식을 설명하는 예시는 공개 문서에 기반한 개념 예시이며, 실제 내부 형식이나 실행 로그가 아닙니다.

## 1. 소프트웨어 스택을 읽는 두 가지 관점

### 1.1 각 계층은 무엇을 담당하나

리벨리온 백서의 소프트웨어 스택은 모델을 작성하는 프레임워크부터 NPU 하드웨어까지를 기능별로 나눕니다 [1].

![프레임워크, 컴파일러와 Compute Library, 런타임, 드라이버, 펌웨어, 하드웨어로 이어지는 스택](../assets/06-npu-sw-architecture/rebellions-software-stack.png)

*그림 6-1. 리벨리온의 소프트웨어 스택. 출처: [1] Figure 1*

| 계층 | 역할 |
|---|---|
| ML Frameworks | PyTorch·TensorFlow로 모델과 계산을 표현합니다. |
| Compiler | 모델을 그래프 중간 표현으로 바꾸고, 대상 칩이 실행할 명령으로 변환합니다. |
| Compute Library | 행렬 곱, 정규화, 활성화 등 저수준 연산의 실행 방법을 제공합니다. |
| Runtime Module | 컴파일 결과를 적재하고 메모리 할당, 데이터 전송, 실행을 관리합니다. |
| Driver | 운영체제와 NPU 사이의 인터페이스를 제공하고 실행 요청을 장치에 전달합니다. |
| Firmware | 칩 내부에서 동작하며 Command Processor의 작업을 제어합니다. |
| RBLN Backend | ATOM 등 실제 NPU 하드웨어입니다. |

여기서 **Compute Library는 컴파일러와 협력하는 구성 요소**입니다. 컴파일러가 연산 종류와 텐서 형상(shape)을 전달하면, Compute Library는 뉴럴 엔진(Neural Engine, NE)이 실행할 프로그램을 만들고 타일링 방식, 필요한 SRAM 크기, 예상 연산 시간 등의 정보를 제공합니다. 컴파일러는 이 정보를 이용해 모델 전체의 실행 계획을 구성합니다 [2].

컴파일러가 만든 **Command Stream**은 Command Processor가 읽을 명령열로서 런타임에 전달됩니다.

Compute Library가 만든 **Program Binary**는 Neural Engine이 실행할 프로그램으로서 런타임에 전달됩니다.

따라서 그림에서 Compute Library가 런타임과 연결되어 있다고 해서, 런타임에 도달한 뒤에야 Compute Library가 사용된다는 뜻은 아닙니다. 컴파일 과정에서 만들어진 서로 다른 실행 산출물이 런타임으로 전달된다고 이해하면 됩니다 [1][2]. 또한 그림 맨 아래의 `RBLN Backend`는 하드웨어를 뜻하므로, 컴파일러 내부의 Backend와 구분해야 합니다.

### 1.2 기능 계층과 패키지 계층은 다르다

SDK 문서의 그림은 같은 스택을 사용자에게 제공되는 API와 패키지 중심으로 보여줍니다 [3].

![ATOM용 RBLN SDK의 모델 API, 컴파일·런타임·프로파일 API와 드라이버 계층](../assets/06-npu-sw-architecture/rbln-sdk-stack-atom.png)

*그림 6-2. ATOM용 RBLN SDK 스택. 출처: [3]*

백서에서는 Runtime Module이 독립된 기능 계층입니다. 반면 SDK에서는 `rebel-compiler` 패키지가 컴파일 API뿐 아니라 런타임과 프로파일링 API도 제공합니다. 패키지 이름에 compiler가 들어 있다고 해서 그 안의 모든 기능이 컴파일 시점에만 동작하는 것은 아닙니다 [3][4].

모델 API 계층에는 `optimum-rbln`과 `vllm-rbln`이 있습니다. 이 장의 ATOM 경로에서는 vLLM이 `optimum-rbln`을 통해 준비된 모델을 사용합니다. 그림의 `model_impl: transformers` 경로가 이에 해당합니다. 다른 칩의 모델 구현 경로와 섞어 읽지 않는 것이 중요합니다 [3].

### 1.3 무엇을 언제 정하는가

스택을 이해할 때에는 계층 이름과 함께 **결정이 이루어지는 시점**을 봐야 합니다. 다음은 발표에서 다룬 작업을 시점별로 정리한 것입니다 [2][4][5].

| 시점 | 주요 담당 | 정하거나 수행하는 일 |
|---|---|---|
| 양자화 준비 | SDK 밖의 양자화 도구 | 가중치 양자화와 필요한 스케일 정보 준비 |
| 컴파일 | Model API, Compiler, Compute Library | 입력 형상, 연산 융합, 타일 크기, 엔진별 분담, SRAM 배치, DMA 순서, 의존성 계획 |
| 로드 | Runtime | 디바이스 메모리 할당, 실제 주소 반영, 가중치 업로드, 명령 버퍼 준비 |
| 실행 | Runtime, Driver, 하드웨어 | 입력 전송, 명령 제출, 완료 추적, 의존성 동기화, 값에 따라 달라지는 주소 계산 |
| 서빙 | vLLM 스케줄러 | 요청 묶기, 실행할 배치 선택, KV 캐시 블록 관리 |

ATOM의 특징은 연산 순서와 메모리 사용 계획의 많은 부분을 컴파일 시점으로 옮긴다는 점입니다. 그러나 실행 중의 일이 없어지는 것은 아닙니다. 실제 작업의 완료 시점은 실행해야 알 수 있고, 입력값에 따라 달라지는 일부 주소도 실행 중에 계산해야 합니다. 서빙 계층의 요청 스케줄링 역시 계속 이루어집니다.

## 2. Quantizer: 양자화된 모델을 컴파일 가능한 형태로 연결하기

### 2.1 양자화와 양자화 모델 로딩은 다른 일이다

양자화(quantization)는 가중치나 활성값을 낮은 정밀도로 표현하는 과정입니다. 보정(calibration)은 대표 입력을 이용해 값의 분포를 살펴보고 양자화에 필요한 범위나 스케일을 정하는 과정입니다. 다만 모든 스케일이 미리 저장되는 것은 아닙니다. 동적 활성값 양자화에서는 실행 중에 활성값의 스케일을 구할 수도 있습니다. scale과 zero point, granularity 같은 양자화의 기본 개념은 [04. Low Precision & Quantization: 성능과 효율 사이](https://wikidocs.net/504045)에서 다룹니다.

발표에서 다룬 RBLN 경로는 **이미 양자화된 Hugging Face 체크포인트를 받아 컴파일하는 흐름**입니다. `optimum-rbln`의 로더는 체크포인트에 저장된 가중치와 양자화 정보를 읽어 적절한 레이어에 넣습니다. 이 로딩 작업을 원래 모델을 보정하고 양자화하는 작업과 구분해야 합니다 [6].

### 2.2 체크포인트에서 커널까지

발표의 예시는 `RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a8` 체크포인트의 `q_proj` 레이어입니다. W8A8은 가중치(weight)와 활성값(activation)을 각각 8비트로 다룬다는 뜻입니다. 이 체크포인트의 `q_proj.weight`는 INT8의 `[4096, 4096]` 텐서이고, `weight_scale`은 BF16의 `[4096, 1]` 텐서입니다 [7].

| 단계 | 입력 또는 핵심 값 | 처리 후의 형태 |
|---|---|---|
| 체크포인트 준비 | INT8 가중치와 `weight_scale` | 저장된 양자화 텐서와 설정 |
| `optimum-rbln` 로딩 | 레이어 이름, 가중치, 스케일 | 양자화용 Linear 레이어와 정규화된 스케일 버퍼 |
| 그래프 캡처 | 양자화 레이어의 `forward` | 스케일 곱셈, 역양자화, 행렬 연산이 드러나는 계산 그래프 |
| 컴파일러 최적화 | 계산 그래프의 연산 패턴 | 역양자화와 행렬 곱 등을 융합한 실행 커널 |

`optimum-rbln` v0.12.0의 해당 로더는 모든 레이어를 무조건 교체하지 않습니다. `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`에 해당하는 Linear 레이어를 양자화 레이어로 교체하고 필요한 값을 채웁니다. INT8 예시에서는 `QIntLinear`로 교체되며, `weight_scale`은 `[4096, 1]` 형상을 유지하면서 FP32 버퍼에 들어갑니다 [6].

INT8 레이어의 계산을 간단히 쓰면 다음과 같습니다. 실제 소스 전체를 옮긴 코드가 아니라, 스케일이 계산에 참여하는 위치를 나타낸 식입니다.

```text
정수 가중치: weight_q
가중치 스케일: weight_scale
양자화된 입력: x_q
입력 스케일: x_scale

y ≈ linear(x_q, weight_q × weight_scale) × x_scale
```

핵심은 스케일이 단순한 부가 정보로만 남지 않는다는 점입니다. `forward` 안에서 PyTorch 연산으로 표현되므로, 컴파일러가 그래프를 캡처할 때 스케일을 적용하는 계산도 함께 보게 됩니다. `optimum-rbln`은 이 계산이 드러나도록 레이어를 구성하고, 컴파일러는 그래프의 연산 패턴을 최적화합니다. v0.12.0 릴리스 노트에는 역양자화와 행렬 곱의 융합이 소개되어 있습니다 [6][8].

따라서 “일반 Hugging Face 모델에서 scale을 읽는다”는 설명에는 조건이 필요합니다. **지원되는 양자화 설정과 텐서를 가진 체크포인트가 입력되어야** 해당 처리가 가능합니다. 최종 커널에서 역양자화된 가중치 전체를 별도 메모리에 생성한다고도 단정할 수 없습니다. 위 식은 계산의 의미를 보여주며, 실제 실행 방식은 컴파일러의 융합 결과에 따라 달라집니다.

## 3. Model API: optimum-rbln, torch-rbln, vllm-rbln

### 3.1 모델, 연산, 요청을 다루는 세 가지 입구

세 패키지는 같은 NPU를 사용하지만 다루는 단위가 다릅니다. `optimum-rbln`은 Hugging Face 모델을 컴파일·실행하는 모델 API이고, `torch-rbln`은 PyTorch에 `rbln` 디바이스를 연결합니다. `vllm-rbln`은 여러 추론 요청을 처리하는 vLLM의 RBLN 플랫폼 플러그인입니다 [9][10][11].

| 구분 | optimum-rbln | torch-rbln | vllm-rbln |
|---|---|---|---|
| 주된 단위 | 모델 또는 모델의 하위 그래프 | 개별 PyTorch 연산 | 추론 요청과 배치 |
| 사용 형태 | `from_pretrained(..., export=True)` | `model.to("rbln")` | `vllm serve` |
| 컴파일 시점 | 모델을 미리 컴파일 | 연산의 첫 실행에서 컴파일 후 캐시 | ATOM에서는 optimum 경로의 컴파일 결과 사용 |
| 대표 결과물 | `.rbln` 파일과 모델 설정 | 재사용할 연산 캐시 | 컴파일된 모델을 이용하는 서빙 엔진 |
| 주요 용도 | 모델 배포 준비 | 기존 PyTorch 코드 실행과 진단 | OpenAI 호환 API 등 모델 서비스 |

`optimum-rbln`은 사전 컴파일(Ahead-of-Time, AOT) 경로입니다. LLM에서는 프리필(prefill)과 디코드(decode)의 계산 특성이 다르므로 그래프를 따로 준비할 수 있습니다. 결과 디렉터리에는 `prefill.rbln`, `decoder_batch_N.rbln`, `rbln_config.json` 같은 파일이 만들어집니다. 실제 구성은 모델과 설정에 따라 달라집니다 [9].

`torch-rbln`은 즉시 실행(eager execution) 방식이지만, 컴파일을 전혀 하지 않는다는 뜻은 아닙니다. 연산별로 형상과 자료형에 맞는 실행 결과를 컴파일하고 캐시해 재사용합니다. 발표 기준 버전에서는 양자화 모델 지원도 `optimum-rbln` 경로와 같지 않습니다 [10].

ATOM의 서빙 경로를 단순화하면 다음과 같습니다 [11].

```text
vllm-rbln: 요청과 배치 관리
    → optimum-rbln: Hugging Face 모델을 .rbln으로 준비
        → rebel-compiler: 컴파일과 런타임 API

torch-rbln: PyTorch 연산별 실행
    → rebel-compiler
```

### 3.2 CPU fallback도 두 계층에서 발생한다

CPU 폴백(fallback)은 NPU 경로로 처리하기 어려운 계산을 CPU에서 수행하는 것입니다. 어느 계층이 그 결정을 내리는지에 따라 확인 방법이 달라집니다.

**`torch-rbln`의 eager 경로**에서는 개별 연산이 호출될 때 지원 조건을 검사합니다. v0.12.0 문서에는 FP16·BF16 이외의 입력 자료형, 마지막 차원이 64의 배수가 아닌 경우, 0이 아닌 storage offset 등이 CPU 처리 조건으로 설명되어 있습니다. NaN·Inf 입력이나 미지원 연산도 확인 대상입니다. 따라서 FP32 입력으로 실행하면서 `rbln` 디바이스를 지정했다는 사실만으로 NPU 연산이라고 판단하면 안 됩니다. 이 경로는 `torch.rbln.explain()`으로 진단할 수 있습니다 [10].

**모델을 정적으로 컴파일하는 경로**에서는 컴파일러가 그래프를 분석하며 일부 계산을 host op로 남깁니다. 컴파일된 그래프에는 device op, host op, 메모리 복사, 집합 통신 등의 노드가 함께 존재할 수 있습니다. 런타임은 이 그래프를 따라 CPU와 NPU의 작업을 실행합니다 [4].

이 경우에는 컴파일 결과의 `inspect()` 정보에서 `host_op_reason`을 확인합니다. 발표에서 소개한 문서 예시의 `BreakReason.Unsupported`는 미지원 연산을, `BreakReason.WrongShape`는 지원하지 않는 형상 조건을 나타냅니다. 특정 연산이 언제나 CPU에서 실행된다는 목록이 아니라, 해당 컴파일 결과가 그렇게 나뉜 이유를 읽는 정보입니다 [12].

## 4. Compiler: 모델 코드가 실행 산출물로 바뀌는 과정

### 4.1 Frontend와 Backend를 나누는 이유

프런트엔드(Frontend)는 입력 프레임워크의 표현을 받아 계산의 의미를 공통 형태로 옮깁니다. 백엔드(Backend)는 그 계산을 대상 하드웨어에서 수행할 방법으로 바꿉니다. 두 부분 사이에는 중간 표현(Intermediate Representation, IR)이 있습니다 [1].

공통 IR이 없다면 입력 프레임워크와 대상 칩의 조합마다 변환 경로를 따로 만들어야 합니다. 예를 들어 입력 경로 4개와 대상 칩 2개를 각각 직접 연결하면 8개의 조합이 생깁니다. 공통 IR을 두면 입력을 IR로 옮기는 부분과 IR을 칩에 맞게 변환하는 부분을 재사용할 수 있습니다. 이 숫자는 구조를 설명하기 위한 예시이며, 실제 RBLN 내부 구현 모듈의 개수를 뜻하지 않습니다.

Frontend에서는 모델 그래프를 추출하고 중복 노드를 제거합니다. 가중치를 연결하고 노드를 병합하며 병렬화를 위한 그래프 분할도 수행합니다. Backend에서는 SRAM 용량, Neural Engine 구성, 데이터 전송 경로와 같은 대상 칩의 조건을 반영합니다 [1][2].

이를 “무엇을 계산하는가”와 “이 칩에서 어떻게 계산하는가”로 구분하면 이해하기 쉽습니다. 다만 모든 최적화가 이 경계에서 완전히 나뉘는 것은 아닙니다. 연산 융합처럼 양쪽에서 서로 다른 수준으로 이루어지는 작업도 있습니다.

### 4.2 모델 코드는 어떤 형태로 변하는가

예시 모델을 `Linear → RMSNorm → Linear`로 두고, 단계별로 남는 정보를 살펴보겠습니다.

```python
# 계산 흐름을 보여주는 예시입니다.
y = fc1(x)
y = norm(y)
out = fc2(y)
```

| 단계 | 표현 예시 | 새로 드러나거나 정해지는 정보 |
|---|---|---|
| 모델 코드 | `nn.Module`, `forward` | 계산의 의미와 가중치 사용 |
| 캡처한 그래프 | `linear → pow → mean → add → rsqrt → mul → …` | 연산의 연결 관계와 입력 형상 |
| 통합 그래프 IR | `Dense(W1) → RMSNorm → Dense(W2)` | 중복 제거, 노드 병합, 가중치 연결 |
| 칩에 맞춘 중간 표현 | `NE0: 타일 전송 → 연산 → …` | 타일, 엔진별 분담, 버퍼, 의존성 |
| 실행 코드 | Command Stream, Program Binary | CP와 NE가 수행할 명령과 프로그램 |
| 배포 파일 | `.rbln` | 그래프, 실행 코드, 메모리 정보 등을 담은 패키지 |

> 표의 통합 IR, 칩별 중간 표현, 명령 예시는 백서의 처리 과정을 풀어 쓴 개념 표현입니다. `Dense` 등의 표기를 RBLN의 실제 내부 연산 이름으로 해석하면 안 됩니다. 공개 문서로 확인할 수 있는 입출력 API와 파일 구성은 다음 절에서 별도로 설명합니다 [1][2][4].

앞쪽으로 갈수록 모델의 계산 의미를 읽기 쉽고, 뒤쪽으로 갈수록 하드웨어의 메모리와 실행 단위가 구체화됩니다. 컴파일이 끝난 `.rbln`은 원래 Python 코드 자체가 아니라, 대상 NPU를 위해 준비한 실행 결과물입니다.

### 4.3 그래프 캡처와 고정 형상

![PyTorch와 TensorFlow 입력에서 컴파일 결과와 런타임 실행으로 이어지는 API 흐름](../assets/06-npu-sw-architecture/rbln-compiler-apis.png)

*그림 6-3. RBLN Compiler와 Runtime API의 연결. 출처: [13]*

v0.12.0의 `compile_from_torch`는 기본적으로 `torch.export`의 non-strict 경로로 그래프 캡처를 시도하고, 실패하면 `torch.jit.trace` 경로를 사용합니다. `torch.compile(backend="rbln")`은 TorchDynamo를 이용하는 별도의 진입점이며, 문서에서는 `dynamic=False`로 사용하는 경로를 설명합니다 [12][13].

정적 계획을 만들려면 텐서 형상을 알아야 합니다. 그렇다고 서비스의 모든 입력 길이가 같아야 한다는 뜻은 아닙니다. 여러 형상을 미리 준비하는 버킷팅(bucketing)을 사용할 수 있습니다. `input_info`에 여러 입력 형상을 제공해 각각 컴파일하면, 런타임이 입력 형상에 맞는 버킷을 선택합니다 [14].

여기서 컴파일러는 **준비된 각 형상에 맞는 실행 계획**을 만들고, 런타임이나 서빙 계층은 **지금 실행할 계획**을 고릅니다. 입력이 올 때마다 임의의 새 형상에 대해 같은 정적 계획을 그대로 사용할 수 있다는 의미는 아닙니다.

## 5. 모델 컴파일의 네 단계

리벨리온 소프트웨어 스택 백서는 모델 컴파일을 Operator Fusion, Large Operator Split, Operator Scheduling, Command Generation의 흐름으로 보여줍니다 [1]. 컴파일러 백서의 세부 설명을 이 네 단계에 맞춰 읽으면, 연산 그래프가 명령열로 바뀌는 과정을 따라가기 쉽습니다 [2].

![연산 융합, 큰 연산 분할, 스케줄링, 명령 생성과 Neural Engine 실행의 관계](../assets/06-npu-sw-architecture/model-compilation-process.png)

*그림 6-4. 모델 컴파일 과정. 출처: [1] Figure 2*

> 원본 그림의 왼쪽 상자에는 `Runtime`이라고 적혀 있지만, 백서 본문에서는 이 변환 과정을 컴파일러의 작업으로 설명합니다. 그림의 상자 이름만으로 이 작업들이 매 추론 때 런타임에서 수행된다고 해석하지 않습니다.

### 5.1 Operator Fusion: 연산을 합친다

연산 융합(operator fusion)은 여러 연산을 함께 처리해 불필요한 중간 데이터 이동과 실행 오버헤드를 줄이는 작업입니다. Frontend와 Backend 모두 관련되지만 최적화하는 수준이 다릅니다 [1][2].

Frontend에서는 공통 부분식 제거(Common Subexpression Elimination, CSE)로 중복 계산을 줄이고, 불필요한 코드 제거(Dead Code Elimination, DCE)로 결과에 영향을 주지 않는 계산을 없앱니다. 작은 연산으로 풀린 패턴을 더 큰 의미 단위로 묶을 수도 있습니다. 다음은 RMSNorm을 예로 든 개념 표현입니다.

```text
변환 전: linear → pow → mean → add → rsqrt → mul → mul → linear
변환 후: Dense(W1) → RMSNorm → Dense(W2)
```

Backend에서는 대상 칩의 실행 자원을 고려한 융합이 중요합니다. 텐서 연산과 벡터 연산을 함께 처리하거나 중간 결과를 SRAM에서 이어 받아, Shared Memory나 Scratch Pad에 대한 접근을 줄일 수 있습니다. 양자화 모델의 역양자화와 행렬 곱을 융합하는 것도 관련 사례입니다 [1][8].

예를 들어 첫 Linear의 출력을 다음 정규화 연산이 바로 사용한다면, 그 중간값을 외부 DRAM으로 내보냈다가 다시 읽는 일을 줄이는 것이 목표입니다. 다만 위 그래프 예시만으로 실제 커널 수나 SRAM 상주 여부가 확정되는 것은 아닙니다. **이 단계의 산출물은 어떤 계산들을 함께 처리할지 정리한 그래프**이며, 구체적인 메모리 배치는 뒤의 단계와 함께 결정됩니다.

### 5.2 Large Operator Split: 큰 연산을 쪼개고 나눈다

모델의 큰 텐서가 칩 내부 메모리에 한꺼번에 들어가지 않을 수 있습니다. 컴파일러는 연산을 작은 단위로 분할(splitting)하고, 함께 처리하면 데이터 이동을 줄일 수 있는 연산을 묶습니다(grouping). 타일링(tiling)은 큰 계산을 작은 조각으로 나누어 메모리와 연산기에 맞추는 과정입니다 [2].

ATOM 백서의 구성은 Neural Engine 8개, 엔진별 Scratch Pad 4 MB, Shared Memory 32 MB입니다 [15]. FP16 가중치 `[2048, 2048]`의 원소 데이터만 계산해도 `2048 × 2048 × 2`바이트, 즉 8 MiB입니다. 가중치 하나가 Scratch Pad보다 크므로 일부만 올려 계산하는 방식이 필요합니다. 실제로는 입력, 출력, 임시 버퍼도 함께 고려해야 합니다.

더 큰 `[8192, 2048]` FP16 가중치는 원소 데이터만 32 MiB입니다. 이 역시 여러 조각으로 나누어 처리해야 하는 상황을 설명하는 예시입니다. 여기의 MiB는 바이트 수로 계산한 단위이고, 하드웨어 용량의 MB 표기는 백서를 따릅니다. 이 계산은 실제 모델을 측정한 결과가 아닙니다.

이때 Compute Library가 연산과 텐서 형상에 맞는 프로그램을 만들고, 필요한 SRAM과 예상 연산 시간 등의 정보를 제공합니다. 컴파일러는 이를 이용해 타일 크기, 엔진별 작업 분담, 함께 처리할 연산 묶음을 계획합니다 [2].

**이 단계에서 구체화되는 것은 연산의 조각 크기와 배치입니다.** 큰 행렬 곱 하나가 여러 타일의 작업으로 바뀌고, 각 타일을 어느 Neural Engine에서 처리할지가 정해집니다.

### 5.3 Operator Scheduling: 순서, 버퍼, 의존성을 정한다

타일을 나누는 것만으로는 실행 계획이 완성되지 않습니다. 어느 타일을 먼저 가져올지, 데이터를 어디에 둘지, 그 공간을 언제 재사용할지도 정해야 합니다 [2].

버퍼화(bufferization)는 추상적인 텐서 값을 실제 메모리 버퍼에 대응시키는 작업입니다. 컴파일러는 버퍼 수명(lifetime), 즉 값이 만들어진 뒤 마지막으로 사용될 때까지의 기간을 분석합니다. 수명이 겹치지 않는 값은 같은 메모리 공간을 재사용할 수 있습니다. 반대로 아직 읽는 중인 데이터를 다음 전송이 덮어쓰면 안 됩니다. 타일링과 파이프라인이 성능에 주는 효과 자체는 [03. Model Optimization: NPU 100% 활용하기](https://wikidocs.net/504044)에서 다룹니다.

이 계획을 이용하면 다음과 같은 이중 버퍼링(double buffering)을 구성할 수 있습니다. 아래는 전송과 연산을 겹치는 원리를 보여주는 가상 일정이며, 실제 시간 측정값이 아닙니다.

| 구간 | DMA 전송 | 연산 |
|---|---|---|
| t0 | tile 0을 버퍼 A에 적재 | 대기 |
| t1 | tile 1을 버퍼 B에 적재 | 버퍼 A의 tile 0 처리 |
| t2 | tile 2를 버퍼 A에 적재 | 버퍼 B의 tile 1 처리 |
| t3 | tile 3을 버퍼 B에 적재 | 버퍼 A의 tile 2 처리 |

각 연산은 자기 타일의 전송이 끝나야 시작할 수 있습니다. 다음 전송은 재사용할 버퍼를 이전 연산이 모두 읽은 뒤에 시작해야 합니다. 컴파일러는 연산이 읽고 쓰는 DRAM·SRAM 영역을 분석해 이 의존성을 표현합니다 [2].

**이 단계의 산출물은 연산 순서, SRAM 배치, 버퍼 재사용 조건과 대기 관계입니다.** 실제로 전송이 끝났는지 확인하고 대기 조건을 해소하는 일은 실행 시점의 하드웨어가 담당합니다 [5].

### 5.4 Command Generation: 실행할 명령과 프로그램을 만든다

마지막으로 컴파일러는 메모리 이동과 계산이 가능한 한 겹치도록 명령 순서를 정하고 실행 코드를 생성합니다. ATOM에서는 Neural DMA가 디바이스 DRAM과 NE의 Scratch Pad 사이를, Task DMA가 디바이스 DRAM과 Shared Memory 사이를 연결합니다 [2][5].

앞 단계의 계획을 명령 관점에서 간단히 표현하면 다음과 같습니다.

```text
cmd 0: Task DMA로 가중치 조각을 Shared Memory에 적재
cmd 1: Neural DMA로 필요한 타일을 Scratch Pad에 적재
cmd 2: 준비된 타일에 대해 Dense 연산 실행 — 해당 전송 완료 후 시작
cmd 3: 필요한 출력이 준비되면 RMSNorm 실행
...
```

> 위 목록은 데이터 이동과 계산의 관계를 설명하는 의사 명령입니다. 실제 명령 인코딩, 명령별 필드, 프로그램을 지정하는 주소나 식별자의 형식은 나타내지 않습니다.

**Command Stream은 Command Processor(CP)가 소비하는 명령열**입니다. **Program Binary는 Neural Engine이 실행하는 프로그램**입니다. 두 산출물은 실행 주체가 다르지만 하나의 모델을 실행하기 위해 함께 사용됩니다. NPU가 기대하는 배치로 준비한 가중치 등과 함께 `.rbln`에 담깁니다 [1][4].

### 5.5 .rbln에는 무엇이 들어 있나

`.rbln`은 가중치 파일만도, 기계어 파일 하나만도 아닙니다. 컴파일러가 만든 실행 계획과 이를 실행하는 데 필요한 정보를 묶은 결과물입니다 [4].

| 구성 | 내용 | 사용하는 곳 |
|---|---|---|
| Compiled Graph | 계산 흐름을 나타내는 방향성 비순환 그래프(DAG). device op, host op, 복사, 집합 통신 등을 포함 | Runtime |
| Program Binary | NPU에서 실행할 프로그램 | Neural Engine |
| Command Stream | CP용 명령열과 재배치 정보 | Command Processor, Runtime |
| Memory & I/O | 입력·출력·가중치·중간 버퍼의 메모리 계획 | Runtime |
| Weights | NPU가 기대하는 레이아웃의 가중치 | 실행할 연산 |
| Metadata·Profile Info | 구조, 컴파일 정보, 프로파일링 정보 | 실행·분석 도구 |

컴파일할 때에는 실행할 장치에서 실제로 어느 주소를 할당받을지 알 수 없습니다. 따라서 명령열에는 나중에 주소를 반영할 위치를 기록하는 재배치 테이블(relocation table)이 필요합니다. 런타임은 메모리를 할당한 뒤 이 정보를 이용해 주소를 수정합니다 [4].

즉, **컴파일 시점에는 메모리 사용 계획을 만들고, 로드 시점에는 그 계획을 실제 디바이스 메모리에 연결합니다.** 이 구분이 있어야 컴파일러의 메모리 배치와 런타임의 메모리 할당이 같은 말처럼 보이지 않습니다.

## 6. Runtime과 Driver: 컴파일 결과를 장치에서 실행하기

### 6.1 로드와 실행을 구분한다

다음은 이미 컴파일한 모델을 불러와 사용하는 형태입니다. `batch`에는 해당 모델이 요구하는 입력 텐서가 준비되어 있다고 가정합니다 [12].

```python
import rebel

module = rebel.Runtime("resnet50.rbln", tensor_type="pt")
output = module(batch)
```

첫 줄의 `Runtime(...)` 생성과 이후의 `module(batch)` 호출은 서로 다른 일을 합니다.

**로드 단계**에서는 디바이스 메모리를 할당하고 재배치 정보를 반영합니다. 가중치와 명령열 같은 정적 데이터를 장치에 복사하며, 실행 요청에 사용할 명령 버퍼(command buffer)를 준비합니다. 디바이스 초기화 등 실행에 필요한 준비도 이 과정에 포함됩니다 [4].

**실행 단계**에서는 입력을 검사하고 호스트에서 장치로 전송합니다. 준비된 명령 버퍼를 명령 큐(command queue)에 제출한 뒤, 완료를 확인하고 출력을 회수합니다. 호스트와 디바이스 사이의 전송은 External HDMA에 대응합니다 [4][5].

![여러 명령을 담은 Command Buffer가 Command Queue에 제출되는 구조](../assets/06-npu-sw-architecture/command-queue.png)

*그림 6-5. Command Buffer와 Command Queue. 출처: [4]*

버킷을 여러 개 준비한 모델은 런타임이 입력 형상에 맞는 실행 결과를 선택할 수 있습니다. 입력값에 따라 달라지는 일부 데이터 이동은 CP가 런타임에서 전달된 값을 이용해 주소를 계산합니다. 정적 컴파일 결과를 실행하더라도 이런 실행 중 처리는 남아 있습니다 [4][14].

### 6.2 이중 버퍼링이라는 이름이 같아도 대상이 다르다

컴파일러의 SRAM 이중 버퍼링은 칩 내부에서 타일 전송과 연산을 겹치는 기법입니다. 앞 절의 버퍼 A와 B가 여기에 해당합니다.

반면 `AsyncRuntime(parallel=2)` 같은 런타임의 동시 처리 기능은 여러 실행을 진행하면서 다음 입력 준비와 장치 실행을 겹치는 맥락입니다. 호스트와 디바이스 사이의 처리 흐름을 다루므로, NE 내부의 SRAM 타일 버퍼 계획과 같은 설정이 아닙니다. 모델의 상태와 실행 제약에 따라 적용 가능성을 확인해야 합니다 [16].

### 6.3 UMD, KMD, Firmware의 경계

![사용자 공간의 Runtime과 UMD, 커널 공간의 KMD 경계](../assets/06-npu-sw-architecture/runtime-umd-kmd.png)

*그림 6-6. Runtime, UMD, KMD의 관계. 출처: [4]*

사용자 모드 드라이버(User Mode Driver, UMD)는 사용자 공간에서 런타임과 커널 드라이버 사이의 통로를 제공합니다. 커널 모드 드라이버(Kernel Mode Driver, KMD)는 운영체제가 장치를 다룰 수 있도록 인터페이스를 제공하고 실행 요청을 장치에 전달합니다. 펌웨어(Firmware)는 칩 안에서 동작하며 CP의 작업을 제어합니다 [1][4].

발표에서는 설치된 소프트웨어의 흔적으로 `librbln-thunk.so`, `librbln-ccl.so`, `librbln-ml.so`를 소개했습니다. 이 중 thunk는 저수준 디바이스 인터페이스, CCL은 여러 NPU 사이의 집합 통신과 관련됩니다. 이 파일들을 모두 같은 역할의 드라이버로 취급해서는 안 됩니다. `librbln-ml`의 세부 역할은 발표에서 확인한 공개 설명만으로 확정하지 않습니다.

이 계층들의 중심 역할은 컴파일된 실행 계획이 실제 장치에서 수행되도록 연결하는 것입니다. 그렇다고 장치 제어와 상태 처리가 전혀 없다는 뜻은 아닙니다. 모델의 연산 융합이나 타일 분할을 계획하는 일과, 운영체제·장치 사이에서 실행을 관리하는 일을 구분하면 됩니다.

## 7. 하드웨어의 집행: Command Processor와 Task Manager

### 7.1 의존성을 정하는 일과 완료를 확인하는 일

컴파일러는 “이 계산은 이 전송이 끝난 뒤 시작해야 한다”는 관계를 미리 정할 수 있습니다. 하지만 그 전송이 실제로 언제 끝났는지는 실행 중에 확인해야 합니다.

ATOM 백서는 Task Manager가 없는 순차 실행과 Task Manager를 사용하는 병렬 실행을 비교합니다. Task Manager는 Neural Engine 가까이에서 작업의 시작과 완료를 관리하고, 의존성에 따른 실행을 조율합니다 [15].

![Command Processor 중심으로 작업 완료와 다음 명령을 순차적으로 처리하는 예시](../assets/06-npu-sw-architecture/task-manager-sequential.png)

*그림 6-7. Task Manager가 없는 순차적 명령 실행의 비교 예시. 출처: [15] Figure 5-1*

![Task Manager가 지역 의존성을 관리해 여러 Neural Engine의 작업을 겹치는 예시](../assets/06-npu-sw-architecture/task-manager-parallel.png)

*그림 6-8. Task Manager를 포함한 병렬 실행의 비교 예시. 출처: [15] Figure 5-2*

모든 세부 작업의 완료를 중앙의 CP가 하나씩 확인해야 한다면 제어 부담이 커집니다. 엔진 가까이에서 작업 큐와 동기화를 관리하면, CP가 각 작업의 완료를 매번 직접 중개하는 부담을 줄일 수 있습니다. **Task Manager가 모델 그래프를 보고 새로운 의존성을 찾아내는 것이 아니라, 컴파일된 의존성 조건을 실행 중에 충족시키며 작업을 진행한다**는 점이 핵심입니다 [5][15].

### 7.2 명령과 task를 나누어 생각하기

명령 수준에서는 “가중치를 가져온다”, “Linear를 계산한다”처럼 큰 작업을 생각할 수 있습니다. 한 Neural Engine의 내부에서는 그 계산이 다시 여러 전송과 부분 연산으로 나뉩니다.

아래는 발표의 예시를 풀어 쓴 것입니다. 실제 ATOM 명령 형식이나 task 개수를 재현한 것은 아닙니다.

```text
모델 수준의 실행 관계
입력 준비 + 가중치 준비
    → Linear 계산
        → RMSNorm 계산
            → 결과 회수

한 Neural Engine 안의 작업 관계
DMA.t0:  타일 0을 Scratch Pad A로 전송
COMP.t0: DMA.t0 완료 후 타일 0 계산
DMA.t1:  타일 1을 Scratch Pad B로 전송
COMP.t1: DMA.t1과 필요한 이전 부분합 계산이 끝나면 진행
STORE:   최종 계산이 끝나면 결과 저장
```

두 번째 타일 전송이 첫 번째 타일 계산과 독립적이라면 두 작업을 겹칠 수 있습니다. 반대로 같은 부분합을 갱신하거나 같은 버퍼를 덮어쓰는 작업은 필요한 순서를 지켜야 합니다. 큐에 작업이 있다는 사실만으로 실행하는 것이 아니라, 선행 작업의 완료와 실행 자원 조건을 함께 만족해야 합니다.

백서의 Task Queue와 Sync Control은 이러한 작업 관리와 동기화를 이해하는 단서입니다. 다만 이 개념도만으로 CP와 Task Manager 사이의 실제 메시지 형식이나 모든 완료 신호의 전달 경로를 확정할 수는 없습니다 [15].

### 7.3 CP에 남는 실행 중 작업

지역 작업의 의존성 관리 외에도 여러 장치를 동기화하거나, 실행값을 이용해 전송 주소를 계산해야 하는 일이 있습니다. SDK의 ATOM 프로파일러 문서에서는 Device Sync와 General Compute Engine 등의 항목으로 이를 구분합니다 [5].

| 작업 | 계획을 만드는 쪽 | 실행 중 수행하는 쪽 |
|---|---|---|
| 연산·전송 사이의 의존성 | Compiler | Neural Engine의 Task Manager와 동기화 하드웨어 |
| 장치 사이의 동기화 | Compiler | Command Processor |
| 값에 따라 달라지는 일부 주소 계산과 분기 | Compiler가 준비한 프로그램 | Command Processor |

따라서 CP가 모든 연산을 직접 계산하는 것도 아니고, Task Manager가 요청 전체를 새로 스케줄링하는 것도 아닙니다. 컴파일러의 계획을 CP와 각 Neural Engine의 제어 장치가 역할을 나누어 실행합니다.

## 8. Profiler로 실행을 확인하기

프로파일러(Profiler)는 모델의 실행 시간을 명령 종류와 하드웨어 경로별로 보여줍니다. 스택을 이해하고 나면 긴 구간이 연산인지, 데이터 이동인지, CPU 처리인지 구분해서 읽을 수 있습니다.

![Neural Engine, DMA, Shared Memory, Command Processor와 호스트 연결을 보여주는 ATOM 블록도](../assets/06-npu-sw-architecture/profiler-atom-block.png)

*그림 6-9. 프로파일러 관점의 ATOM 구성. 출처: [5]*

| 명령 트랙 | 확인할 작업 |
|---|---|
| Neural Engine Clusters | Neural Engine의 계산 |
| Neural DMA | 디바이스 DRAM과 NE Scratch Pad 사이의 전송 |
| Task DMA | 디바이스 DRAM과 Shared Memory 사이의 전송 |
| External HDMA | 호스트 DRAM과 디바이스 DRAM 사이의 전송 |
| Device HDMA / Device Sync | 장치 사이의 전송과 동기화 |
| Host | CPU에서 수행하는 연산. host fallback도 포함 |
| General Compute Engine | CP가 실행 중 수행하는 프로그램 |

RBLN Profiler는 `rebel-compiler`와 함께 제공되며, 실행 추적(trace)을 Perfetto에서 확인하는 흐름을 지원합니다 [17]. 예를 들어 DMA와 연산 구간이 겹치는지 살펴보면 데이터 미리 가져오기(prefetch)와 연산 중첩의 효과를 확인할 수 있습니다. 양자화 전후를 비교할 때에는 DMA 구간뿐 아니라 연산 시간과 전체 지연 시간도 함께 보아야 합니다. 가중치 크기가 줄었다는 사실만으로 실제 병목이 개선됐다고 단정할 수는 없습니다.

프로파일러와 장치 상태 도구도 구분합니다. `rbln-smi`는 장치 상태를 확인하는 도구이고, Metrics Exporter의 `rbln_npu_power`는 전력 관측에 사용하는 지표입니다. 발표 기준 SDK에서는 기존 `rbln-stat` 대신 `rbln-smi`를 안내합니다 [18][19]. 이 장에서는 새로운 측정 결과를 제시하지 않으며, 각 도구로 무엇을 관찰하는지에 초점을 맞춥니다.

## 9. 개념을 담당 계층에 연결하기

앞의 흐름을 작업 중심으로 다시 정리하면 다음과 같습니다. 같은 용어가 나와도 계획하는 계층과 실행하는 계층이 다를 수 있습니다.

| 작업 | 담당 계층 | 시점 |
|---|---|---|
| 가중치 양자화, 필요한 보정과 스케일 준비 | SDK 밖 양자화 도구 | 모델 준비 |
| 양자화 레이어 교체, 저장된 스케일 로드 | optimum-rbln | 컴파일 전 |
| 그래프 정리와 연산 융합 | Compiler | 컴파일 |
| 타일 크기, 필요 SRAM, 엔진별 작업 분담 | Compiler + Compute Library | 컴파일 |
| 버퍼 수명과 SRAM 이중 버퍼링 | Compiler | 컴파일 |
| DMA 순서와 명령열 생성 | Compiler | 컴파일 |
| 의존성 동기화 | 계획: Compiler, 실행: Task Manager 등 | 컴파일 / 실행 |
| 프리필·디코드 그래프 준비 | optimum-rbln | 컴파일 |
| 요청 묶기와 실행할 배치 선택([10장](https://wikidocs.net/504064)) | vllm-rbln | 서빙 |
| CPU 폴백 결정 | eager: torch-rbln, 정적 그래프: Compiler | 실행 / 컴파일 |
| 실제 메모리 할당과 주소 반영 | Runtime | 로드 |
| 명령 제출과 완료 처리 | Runtime → UMD → KMD → 하드웨어 | 실행 |
| 전송·연산 시간 관찰 | Profiler | 실행 분석 |

## 10. 부록

### 10.1 NVIDIA 스택과 역할 비교

아래 표는 발표의 대응표를 역할 중심으로 정리한 것입니다. NVIDIA의 TensorRT·CUDA 계층과 RBLN 스택 사이에 일대일 호환 관계가 있다는 뜻은 아닙니다 [1][4][20][21].

| 역할 | NVIDIA | RBLN ATOM |
|---|---|---|
| 모델 API / 서빙 | PyTorch, Hugging Face / vLLM | optimum-rbln, torch-rbln / vllm-rbln |
| 컴파일러 / 빌더 | TensorRT builder → engine | rebel-compiler → .rbln |
| 연산 라이브러리 | cuBLAS, cuDNN, CUTLASS | Compute Library |
| 런타임 | CUDA Runtime, TensorRT Runtime | RBLN Runtime |
| 집합 통신 | NCCL | rbln-ccl |
| 드라이버 | CUDA Driver, NVIDIA 커널 드라이버 | UMD, RBLN KMD |
| 장치 내부 실행 제어 | 워프(warp)의 실행을 관리하는 하드웨어 스케줄러 | 컴파일된 계획을 집행하는 Task Manager와 CP |
| 관측 | nvidia-smi, DCGM, Nsight | rbln-smi, Metrics Exporter, RBLN Profiler |

GPU도 컴파일과 사전 최적화를 수행하고, NPU에도 실행 중 제어가 있습니다. 비교할 지점은 어느 한쪽에 컴파일러나 스케줄러가 있느냐가 아니라, **어떤 수준의 결정을 미리 하고 어떤 결정을 실행 중에 하는가**입니다. 또한 GPU의 워프 스케줄링과 모델의 연산 그래프 스케줄링은 서로 다른 수준의 작업입니다.

### 10.2 양자화 체크포인트의 두 형식

본문에서는 스케일이 계산 그래프로 이어지는 흐름에 집중했습니다. 여기서는 발표에서 사용한 두 체크포인트의 저장 형태를 비교합니다. 아래 값은 발표 준비 당시 확인한 체크포인트의 예시이며, 모든 W8A8·FP8 모델이 같은 형식을 쓴다는 뜻은 아닙니다.

INT8 W8A8 예시는 `RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a8`입니다 [7].

| layer 0의 텐서 | 자료형 | 형상 |
|---|---|---|
| `q_proj.weight` | INT8 | `[4096, 4096]` |
| `q_proj.weight_scale` | BF16 | `[4096, 1]` |
| `k_proj.weight` | INT8 | `[1024, 4096]` |
| `k_proj.weight_scale` | BF16 | `[1024, 1]` |
| 활성값 스케일 | 별도 고정값으로 저장하지 않음 | 토큰별 동적 계산 |

*표 6-1. 발표에서 사용한 INT8 W8A8 체크포인트의 텐서 예시. 출처: [7]*

FP8과 KV 캐시 양자화 예시는 `RedHatAI/Meta-Llama-3-8B-Instruct-FP8-KV`입니다. `[]`는 원소 하나인 스칼라를 뜻합니다 [22].

| layer 0의 텐서 | 자료형 | 형상 |
|---|---|---|
| `q_proj.weight` | FP8 E4M3 | `[4096, 4096]` |
| `q_proj.weight_scale` | FP32 | `[]` |
| `q_proj.input_scale` | FP32 | `[]` |
| `self_attn.kv_scale` | FP32 | `[]` |

*표 6-2. 발표에서 사용한 FP8·KV 캐시 양자화 체크포인트의 텐서 예시. 출처: [22]*

`optimum-rbln`은 체크포인트의 이름과 형상을 내부 레이어가 기대하는 형태에 맞춥니다. v0.12.0의 `rbln_quantization.py`에 있는 `VARIANT_ALIASES`와 `canonicalize_checkpoint_items`가 이러한 정규화 과정을 이해하는 출발점입니다 [6].

| 체크포인트 표현 | 로딩 후 표현 | 의미 |
|---|---|---|
| `weight_scale`, BF16 `[4096, 1]` | FP32 `[4096, 1]` | 형상은 유지하고 자료형을 맞춥니다. |
| `weight_scale`, FP32 `[]` | FP32 `[4096, 1]` | 스칼라 값을 출력 채널 수에 맞게 확장합니다. |
| `input_scale`, FP32 `[]` | `[1]` 스케일 버퍼 | 정적 활성값 스케일의 저장 형태를 맞춥니다. |
| `self_attn.kv_scale`, FP32 `[]` | `k_scale`, `v_scale` | K와 V가 사용할 스케일로 나누어 연결합니다. |

이 작업은 저장 형식의 차이를 흡수하는 과정입니다. 예를 들어 스칼라 스케일을 여러 채널에 복제하더라도 채널별로 새로운 보정을 수행한 것이 아닙니다. 이미 정해진 같은 스케일을 각 채널의 계산이 사용할 수 있도록 배치한 것입니다.

## 정리

- 양자화 모델 로더는 준비된 가중치와 스케일을 읽어 컴파일 가능한 계산으로 연결합니다.
- Frontend는 계산 그래프를 정리하고, Backend와 Compute Library는 대상 칩의 실행 계획과 프로그램을 만듭니다.
- `.rbln`에는 명령열, 프로그램, 가중치와 메모리 정보가 담기며, Runtime이 이를 실제 장치 메모리에 연결합니다.
- 컴파일러가 의존성을 정하고, Task Manager와 CP가 실행 중 완료와 동기화를 관리합니다.
- 같은 용어라도 담당 계층과 시점을 함께 보아야 CPU 폴백, 이중 버퍼링, 스케줄링을 구분할 수 있습니다.

## 참고

체크포인트의 확인일은 발표 자료를 준비할 때의 기록을 따릅니다. SDK 동작은 발표에서 사용한 v0.12.0 문서를 기준으로 하며, NVIDIA 문서 링크는 원고 작성 시 다시 확인했습니다.

1. 리벨리온, [리벨리온 소프트웨어 스택: 조용한 지원](https://kr.rebellions.ai/rebellions-software-stack-silent-support/), 백서, 2024.
2. 리벨리온, [RBLN 컴파일러 이해하기](https://kr.rebellions.ai/understanding-rbln-compiler/), 백서, 2024.
3. Rebellions, [For AI Engineers](https://docs.rbln.ai/v0.12.0/for_ai_engineers/index.html), RBLN SDK v0.12.0.
4. Rebellions, [RBLN Compiler Deep Dive](https://docs.rbln.ai/v0.12.0/software/api/deep_dive.html), RBLN SDK v0.12.0.
5. Rebellions, [Profiler Architecture](https://docs.rbln.ai/v0.12.0/software/profiler/architecture.html), RBLN SDK v0.12.0, ATOM.
6. Rebellions, [optimum-rbln 양자화 구현: rbln_quantization.py와 qlinear.py](https://github.com/RBLN-SW/optimum-rbln/tree/v0.12.0/src/optimum/rbln/transformers/utils), optimum-rbln v0.12.0.
7. Red Hat AI, [Meta-Llama-3.1-8B-Instruct-quantized.w8a8](https://huggingface.co/RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a8), Hugging Face 모델 설정·체크포인트, 2026-10-21 확인.
8. Rebellions, [Release Notes](https://docs.rbln.ai/v0.12.0/supports/release_note.html), RBLN SDK v0.12.0.
9. Rebellions, [Optimum RBLN Text Model API](https://docs.rbln.ai/v0.12.0/software/optimum/model_api/transformers/text_model/common.html), RBLN SDK v0.12.0.
10. Rebellions, [PyTorch RBLN Execution Semantics](https://docs.rbln.ai/v0.12.0/software/rbln_pytorch/execution_semantics.html), RBLN SDK v0.12.0.
11. Rebellions, [vLLM RBLN Configuration Guide](https://docs.rbln.ai/v0.12.0/software/model_serving/vllm_support/configuration/configuration-guide.html), RBLN SDK v0.12.0.
12. Rebellions, [Python API](https://docs.rbln.ai/v0.12.0/software/api/python/python_api.html), RBLN SDK v0.12.0.
13. Rebellions, [RBLN Compiler APIs](https://docs.rbln.ai/v0.12.0/software/api/index.html), RBLN SDK v0.12.0.
14. Rebellions, [Bucketing](https://docs.rbln.ai/v0.12.0/software/api/python/tutorial/advanced/bucketing.html), RBLN SDK v0.12.0.
15. 리벨리온, [ATOM 아키텍처: GenAI를 위한 최적의 솔루션](https://kr.rebellions.ai/atom-architecture-finding-the-sweet-spot-for-genai/), 백서, 2024.
16. Rebellions, [Concurrent Processing](https://docs.rbln.ai/v0.12.0/software/api/python/tutorial/advanced/concurrent_processing.html), RBLN SDK v0.12.0.
17. Rebellions, [Profiling](https://docs.rbln.ai/v0.12.0/software/profiler/profiling.html), RBLN SDK v0.12.0.
18. Rebellions, [rbln-smi](https://docs.rbln.ai/v0.12.0/software/system_management/management_tools/rbln_smi.html), RBLN SDK v0.12.0.
19. Rebellions, [Metrics Reference](https://docs.rbln.ai/v0.12.0/software/system_management/kubernetes/metrics_reference.html), RBLN SDK v0.12.0.
20. NVIDIA, [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/), NVIDIA 문서, 2026-11-29 확인.
21. NVIDIA, [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/), NVIDIA 문서, 2026-11-29 확인.
22. Red Hat AI, [Meta-Llama-3-8B-Instruct-FP8-KV](https://huggingface.co/RedHatAI/Meta-Llama-3-8B-Instruct-FP8-KV), Hugging Face 모델 설정·체크포인트, 2026-10-21 확인.
