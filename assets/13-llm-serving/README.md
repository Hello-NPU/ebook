# WAVE 발표자료

13장 「AI 모델 서비스 구축」의 비전 모델 사례입니다. 발표 목록의 미연 담당 항목에 대응합니다. LLM·생명과학 모델 실행을 구현했다고 주장하지 않습니다.

- [발표 PPT](wave-seminar.pptx): 16:9, 총 10장, 장별 대본과 출처 노트. 마지막 감사 장표에 예상 질문 12개를 담았습니다.
- [발표 대본](speaker-notes.md): PPT를 열지 않고 읽을 수 있는 대본과 쉬운 답변입니다.
- [실험 근거](experiment-evidence.md): 실행 범위, 정책, 평가, 실패, 한계를 설명합니다.
- [발표 수치](verified-metrics.json): 두 비교를 분리한 실제 측정값입니다.
- [관측 빈도 원본 평가](scheduled-evaluation.json), [CPU 개선 원본 평가](latency-evaluation.json): 사건별 매칭을 포함합니다.
- [실행 근거](execution-evidence.json): 조건, 컴파일 해시, 호출 수, 원본 평가 JSON 해시입니다.

![WAVE 발표 표지](cover-preview.png)

## 형식과 시연

기존 「디자이너의 NPU 실험」 발표의 흰 배경, 파란 강조 `#285EC6`, Pretendard 서체, 큰 제목, 단독 감사 장표 형식을 적용했습니다. 본문 내용은 WAVE 실험으로 새로 작성했습니다. 표와 그래프, 설명 문구는 편집 가능한 요소입니다. 서비스 화면은 실제 UI 정지 화면입니다.

사진 속 제품이나 장면을 AI로 생성하지 않았습니다. 데이터셋의 정지 프레임과 이를 표시한 실제 WAVE 화면만 사용합니다. 발표 시 앱은 별도로 열어 저장된 기록을 시연합니다. PPT 안에 앱이나 원본 영상을 내장한 것은 아닙니다.

본편은 10분 기준입니다. 대본과 시연 9분 20초, 전환 여유 40초를 배정했습니다. 실제 리허설로 측정한 시간은 아닙니다. 표의 7/9는 기존 개발 영상의 ±0.5초 허용 평가이며, 엄격 기준은 2/9입니다. 조건별 1회 예비 측정입니다.

## 이미지 출처

PPT의 컵 사진과 `service-cup-detail.png`, `wake-cup-placed.png`는 Wake Inc.의 [Wake Egocentric 10h sample](https://huggingface.co/datasets/wake-inc/wake-egocentric-10h-sample), episode 203을 사용합니다. 리비전은 `a6b6d1fd2a24b23ea6cc8508904c929baa82f3ed`입니다. 원본 동영상 SHA-256은 `24f462e8c6b16c385928f5166a802bf3a9bf5be0aecc7f26defeecee77fd9be1`입니다.

[보관한 데이터셋 카드](wake-dataset-card.md)는 Apache License 2.0을 명시합니다. [라이선스 전문](apache-2.0.txt)을 함께 제공합니다. 이미지 변경 내역은 전체 프레임 960×540 정규화, 정지 프레임 추출, 슬라이드 배치입니다. 서비스 화면에는 시스템의 검출 상자와 UI가 추가됩니다. 서비스 캡처는 상세 창 상단의 발췌입니다. 원본 영상 전체는 재배포하지 않습니다.

DataClue와 EgoDex는 평가 입력에 포함되지만 해당 영상 파일이나 정지 화면은 이 제출물에 포함하지 않습니다. 평가 JSON의 ID는 원본 실험과 대응하기 위한 식별자입니다.
