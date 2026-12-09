# Mini GPT · 가장 높은 확률을 알면서 왜 굳이 추첨할까?

**발표 주제**　모델이 학습한 확률분포를 생성 목적에 따라 어떻게 쓸까?<br>
**실험 주제**　같은 Light GPT에 `이 영화는`을 100번 입력하고, 선택 규칙만 바꾸면 이어쓰기가 얼마나 달라질까?

## 구현과 검증

![NSMC 리뷰의 BPE 토큰화부터 문장 생성과 감성 분류까지. 전체 테스트 84개 통과.](report-assets/mini-gpt-architecture.png)

![Smoke와 Light의 사전학습 검증 손실 및 감성 분류 정확도. Light 검증 손실은 7.064에서 5.633, 분류 정확도는 51.4%에서 58.4%로 변했다.](report-assets/mini-gpt-scale-results.png)

<details>
<summary>Day별 구현과 검증 근거</summary>

| Day | 구성 요소 | 구현 내용 |
| --- | --- | --- |
| 2 | [Byte-level BPE](src/bpe.py) | 인접 토큰 쌍의 빈도를 세고, 가장 자주 나온 쌍을 병합해 순서를 기록했다. |
| 3 | [Next-token Dataset](src/dataset.py) | 슬라이딩 윈도우를 만들고, 입력보다 한 칸 뒤의 토큰열을 정답으로 사용했다. |
| 4–5 | [Single-head](src/attention_practice.py) · [Multi-head Attention](src/attention.py) | Scaled dot-product attention을 구현하고, 여러 헤드로 나눈 Q·K·V를 코잘 마스크와 함께 계산했다. |
| 6 | [Transformer Block](src/model.py) | LayerNorm, GELU를 사용하는 FeedForward, 잔차 연결을 구현했다. |
| 7 | [GPT와 Greedy 생성](src/model.py) · [손실 계산](src/train.py) | 임베딩부터 어휘별 로짓까지 연결하고, 교차 엔트로피와 다음 토큰을 하나씩 이어 붙이는 생성을 구현했다. |
| 8 | [감성 분류](src/finetune.py) | 출력층을 긍정·부정 분류용으로 바꾸고, 마지막 실제 토큰의 로짓으로 분류했다. |

사전학습과 분류의 학습 루프, 심화 실험의 샘플링 함수는 과제 제공 코드를 사용했다. 구현 과정과 AI 활용 내역은 [구현 보고서](REPORT.md)에 기록했다.

미래 토큰을 바꿔도 이전 위치의 출력 차이는 0.0이었다. 작은 배치 하나를 200회 학습했을 때 손실은 5.718에서 0.0029로 줄었다. Basic은 모델 생성과 파라미터 수 확인까지 진행했다. [학습 곡선](report-assets/loss-curves.png)

</details>

## 구현에서 생긴 의문

Light 모델에 `이 영화는`을 넣자 Greedy 출력에서 **“건가 있는건가 있는건가 있는”**이 반복됐다. 이 한 문장으로 모델이 배운 다른 표현까지 알 수 있을까?

![가상 예시. 다음 토큰 A, B, C의 확률이 60%, 30%, 10%일 때 Greedy는 A를 100% 선택한다. 기본 Sampling은 A, B, C를 60%, 30%, 10% 확률로 선택한다.](report-assets/decoding-probability.svg)

## 실험 · 같은 시작점에서 선택 규칙만 바꾸기

![동일 Light GPT로 Greedy, 기본 Sampling, 낮은 온도, Top-k를 비교했다. 구절 3개, 전략 4개, 시드 100개로 각각 40토큰을 생성했다.](report-assets/decoding-setup.svg)

## 결과 · 첫 선택과 이어쓰기 전체는 어떻게 달랐나?

![이 영화는에서 관찰한 첫 토큰은 Greedy, 기본 Sampling, 낮은 온도, Top-k 순으로 1·84·58·20종이었다. 5회당 서로 다른 이어쓰기는 1·5·5·5개였다.](report-assets/decoding-interpretation.svg)

**‘이 영화는’에서 첫 토큰이 20종으로 줄어든 Top-k도, 이후 39번의 선택을 거치면서 다섯 번마다 서로 다른 문자열 다섯 개를 냈다.** 문장의 자연스러움과 실제로 쓸 만한 후보 수는 아직 사람 평가 전이다. [실험 설계](DECODING_EXPERIMENT.md) · [전체 결과와 생성 예시](DECODING_RESULTS.md)

## 해석 · 언제 1위를 고르고, 언제 분포에서 뽑을까?

![같은 입력에서 1위 경로를 재현할 때는 Greedy, 여러 표현을 탐색할 때는 Sampling. Temperature는 확률의 집중도, Top-k는 후보 범위를 조절한다.](report-assets/decoding-purpose.svg)

낮은 온도는 출력의 일관성을 높일 수 있다. 사실 정확성이 중요한 답변은 별도로 검증해야 한다.

<details>
<summary>사람의 표현과 모델의 분포는 얼마나 닮았을까?</summary>

검증 리뷰에서 `재미` 뒤에는 49건 중 21건에서 `있`이 왔다. 같은 입력에서 모델의 Greedy는 100회 모두 `도`를 골랐다. 기본 Sampling이 따르는 것은 모델이 추정한 분포다.

![재미와 정말 뒤의 사람 리뷰 빈도, 모델 확률, 전략별 선택 빈도](report-assets/first_token_distribution.png)

</details>

> **발표를 마치며**　사람들은 같은 말 뒤에도 서로 다른 감상을 이어 간다. 모델은 그 표현의 패턴을 배우면서, 거기에 담긴 사고의 흔적도 일부 배우는 걸까?

<details>
<summary>재현 환경과 실행 명령</summary>

## 실행 방법

명령은 이 README가 있는 `gpt-lab-v2_JK/`에서 실행한다.

```bash
conda create -n gpt-lab python=3.12 -y
conda activate gpt-lab
python -m pip install -r requirements.txt
python download_data.py
python tools/selfcheck.py --all
```

| 확인할 내용 | 명령 또는 파일 |
| --- | --- |
| GPT 순전파의 텐서 모양과 생성 검증 | `python tools/selfcheck.py --day 7 --trace` |
| 감성 분류와 패딩 처리 검증 | `python tools/selfcheck.py --day 8` |
| Smoke·Light 학습과 분류 | [과제 노트북](gpt-lab.ipynb) |
| Day별 구현 힌트 | [HINTS.md](HINTS.md) |

디코딩 실험에는 `data/light_ckpt.pth`가 필요하다. [과제 노트북](gpt-lab.ipynb)의 Light 사전학습 셀을 실행하면 생성된다. 기존 실험 결과를 보존하려면 새 출력 경로를 지정한다.

```bash
python -m tools.decoding_experiment generate \
  --checkpoint data/light_ckpt.pth --out data/decoding_run_new
python -m tools.decoding_experiment summarize --out data/decoding_run_new
```

실험 코드는 [tools/decoding_experiment.py](tools/decoding_experiment.py)에 있다. 실행 기록, 생성 예시, 집계표와 그래프는 지정한 출력 폴더에 저장된다.

</details>
