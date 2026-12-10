# 6조 딥러닝 실습 · MNIST와 Mini GPT

손글씨 숫자를 분류하는 **NumPy 2층 신경망**과 한국어 영화 리뷰를 이어 쓰는 **Mini GPT**를 구현했다. MNIST에서는 손실의 기울기가 역전파를 거쳐 가중치 갱신으로 이어지는 과정을 검증했다. Mini GPT에서는 다음 토큰을 예측하는 모델을 학습하고, 같은 모델의 출력을 디코딩 전략에 따라 비교했다.

| 폴더 | 다루는 내용 | 바로 보기 |
| --- | --- | --- |
| `mnist-lab/` | MNIST 실습과 구현 기록 | [실습 안내](mnist-lab/README.md) |
| `mnist-lab_JK/` | NumPy 신경망 구현, 검증, MNIST 학습 결과 | [구현 안내](mnist-lab_JK/README.md) · [보고서](mnist-lab_JK/REPORT.md) |
| `gpt-lab-v2_JK/` | BPE, Mini GPT 학습, 리뷰 생성과 감성 분류, 디코딩 실험 | [발표 README](gpt-lab-v2_JK/README.md) · [구현 보고서](gpt-lab-v2_JK/REPORT.md) · [실험 결과](gpt-lab-v2_JK/DECODING_RESULTS.md) |

## MNIST · NumPy로 손글씨 숫자 분류하기

28×28 손글씨 이미지를 입력받아 0~9 중 하나로 분류한다. Affine, ReLU, SoftmaxWithLoss의 순전파와 역전파를 구현하고, SGD로 가중치와 편향을 갱신했다. 작은 배열로 계산값과 텐서 모양을 검증하고, 수치 미분으로 역전파 결과를 확인했다.

![MNIST 테스트 이미지 20장의 정답과 모델 예측](mnist-lab_JK/images/digits_예측.png)

| 확인 항목 | 관찰 결과 |
| --- | --- |
| 전체 테스트 | **36개 통과** |
| 실제 MNIST 학습 | 10 epochs · 학습 손실 **0.4561 → 0.0903** |
| 테스트 정확도 | 10,000장 기준 **97.05%** |

[구현 과정과 오류 기록](mnist-lab_JK/README.md) · [실습 노트북](mnist-lab_JK/mnist_lab.ipynb)

## Mini GPT · 영화 리뷰 생성과 감성 분류

네이버 영화 리뷰(NSMC)를 byte-level BPE로 토큰화하고, 입력을 한 칸씩 밀어 다음 토큰을 정답으로 삼았다. 코잘 멀티헤드 어텐션과 트랜스포머 블록을 연결해 리뷰를 이어 쓰고, 출력층을 교체해 긍정·부정도 분류했다.

![토큰화와 데이터셋부터 GPT의 문장 생성 및 감성 분류까지 이어지는 구현 구조](gpt-lab-v2_JK/report-assets/mini-gpt-architecture.png)

전체 테스트 **84개가 통과**했다. 실제 데이터로 Smoke와 Light를 학습했고, Light의 사전학습 검증 손실은 **7.064 → 5.633**, 감성 분류 검증 정확도는 **51.4% → 58.4%**였다. [규모별 학습과 검증 기록](gpt-lab-v2_JK/REPORT.md#4-규모별-실행)

## 디코딩 실험 · 가장 높은 확률을 알면서 왜 굳이 추첨할까?

Light 모델에 `이 영화는`을 입력하고 Greedy로 이어 쓰자 한 번의 출력 안에서 같은 구절이 반복됐다. 같은 시작 구절에서 다른 후보에도 뽑힐 기회를 주면 어떤 결과가 나오는지 확인했다.

Light 체크포인트 한 개를 고정하고 `이 영화는`, `재미`, `정말`에서 각각 네 전략으로 100회씩, 총 **1,200회** 생성했다. 한 번 생성할 때 40토큰을 덧붙였고, 다음 시도는 원래 구절에서 다시 시작했다.

![‘이 영화는’ 뒤 첫 토큰 종류 수. Greedy 1종, 기본 Sampling 84종, 낮은 Temperature 58종, Top-k 20종.](gpt-lab-v2_JK/report-assets/first-token-counts.svg)

**Greedy**는 매 단계 1위를 선택한다. **Sampling**은 1위 아래의 후보에도 기회를 주므로 같은 시작에서 여러 표현을 탐색할 수 있다. Temperature는 후보 간 확률 차이를 조절하고, Top-k는 추첨 후보의 범위를 정한다. 첫 토큰과 문자열의 종류를 측정했으며, 문장 품질에 대한 사람 평가는 아직 진행하지 않았다.

![리뷰 한 편을 받고 싶을 때의 Greedy와 여러 초안을 탐색할 때의 Sampling](gpt-lab-v2_JK/report-assets/review-generation-goals.svg)

[발표 흐름과 해석](gpt-lab-v2_JK/README.md) · [실험 설계](gpt-lab-v2_JK/DECODING_EXPERIMENT.md) · [상세 수치와 생성 예시](gpt-lab-v2_JK/DECODING_RESULTS.md)

### 발표에서 더 생각해 본 점

사람들은 같은 “이 영화는…” 뒤에도 서로 다른 감상을 이어 간다. GPT는 글에서 그런 표현의 패턴을 배우고, Sampling을 쓰면 모델이 부여한 여러 가능성이 출력에 드러난다.

![사람들이 쓴 감상에서 모델이 확률분포를 학습하고, 샘플링을 통해 여러 이어쓰기를 생성하는 과정](gpt-lab-v2_JK/report-assets/from-reviews-to-language.svg)

## 실행 방법

프로젝트별 폴더에서 진행한다. 의존성 설치, 데이터 준비, 학습 셀 실행 순서는 각각의 README에 있다.

| 작업 | 실행 위치 | 명령 또는 파일 |
| --- | --- | --- |
| MNIST 전체 테스트 | `mnist-lab_JK/` | `python -m pytest tests -q` |
| MNIST 학습 | `mnist-lab_JK/` | [mnist_lab.ipynb](mnist-lab_JK/mnist_lab.ipynb) |
| GPT 전체 테스트 | `gpt-lab-v2_JK/` | `python tools/selfcheck.py --all` |
| GPT 학습과 생성 | `gpt-lab-v2_JK/` | [gpt-lab.ipynb](gpt-lab-v2_JK/gpt-lab.ipynb) |
| 디코딩 실험 재현 | `gpt-lab-v2_JK/` | [체크포인트 준비 및 실행 명령](gpt-lab-v2_JK/DECODING_RESULTS.md#6-재실행과-데이터) |
