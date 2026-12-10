# 6조 Mini GPT · 가장 높은 확률을 알면서 왜 굳이 추첨할까?

**발표 주제**　모델이 학습한 확률분포를 생성 목적에 따라 어떻게 쓸까?<br>
**실험 주제**　같은 Light GPT에 `이 영화는`을 100번 입력하고, 선택 규칙만 바꾸면 이어쓰기가 얼마나 달라질까?

## Mini GPT 구현과 검증

네이버 영화 리뷰를 BPE로 토큰화하고, 입력보다 한 칸 뒤의 토큰을 정답으로 삼아 학습했다. 같은 GPT로 리뷰를 이어 쓰고, 출력층을 교체해 긍정·부정을 분류했다.

![NSMC 리뷰의 BPE 토큰화부터 문장 생성과 감성 분류까지. 전체 테스트 84개 통과.](report-assets/mini-gpt-architecture.png)

**전체 테스트 84개 통과.** Light의 사전학습 검증 손실은 7.064에서 5.633으로 줄었고, 감성 분류 검증 정확도는 51.4%에서 58.4%로 올랐다.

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

## 심화학습에서 생긴 의문

학습한 Light 모델에 `이 영화는`을 입력하고 Greedy로 40토큰을 이어 써 봤다. 생성된 글에는 같은 구절이 여러 번 나왔다. 처음에는 다음 토큰을 맞히도록 학습했으니, 생성할 때도 매번 1위를 고르는 게 당연하다고 생각했다.

> 심화 예제는 다음 토큰을 추첨하고 Temperature와 Top-k로 선택을 조절한다. **가장 유력한 토큰을 이미 아는데, 왜 다른 후보에도 기회를 줄까?**

## 실험 · 같은 구절에서 100번 다시 시작하기

한 번에 토큰 40개를 이어 썼다. 다음 회차에는 원래 구절로 돌아가 같은 모델로 다시 시작했다. `이 영화는`, `재미`, `정말` 세 구절에서 같은 네 전략을 비교했다.

![같은 Light 모델로 Greedy, 기본 Sampling(T=1), 낮은 Temperature(T=0.5), Top-k(k=20, T=1)를 각 구절에서 100회씩 비교해 1,200개를 생성했다.](report-assets/decoding-setup.svg)

## 결과 · ‘이 영화는’ 바로 뒤에 무엇이 나왔나?

![100회 생성에서 관찰한 서로 다른 첫 토큰 수. Greedy 1종, 기본 Sampling 84종, 낮은 Temperature 58종, Top-k 20종.](report-assets/first-token-counts.svg)

40토큰 전체를 비교해도 Greedy는 100번 모두 같은 문자열을 생성했고 샘플링 세 조건은 각각 100개의 서로 다른 문자열을 생성했다. 문장의 자연스러움은 아직 사람 평가 전이다. [실험 설계](DECODING_EXPERIMENT.md) · [전체 측정 결과와 생성 예시](DECODING_RESULTS.md)

## 해석 · 리뷰 하나를 재현할 때와 여러 초안을 탐색할 때

**한 편을 다시 보여주고 싶다면** 같은 모델과 입력에서 매 단계 1위를 고르는 Greedy가 적합하다. **같은 첫 구절로 여러 리뷰 초안을 쓰고 싶다면** 매번 그 구절로 돌아가 샘플링할 수 있다. 예를 들어 다음 토큰의 확률이 60%, 30%, 10%라면 기본 Sampling에서는 첫 후보가 가장 자주 뽑히면서 다른 두 후보로도 글을 이어갈 수 있다.

![설명용 가상 분포. Greedy는 60% 후보 A만 선택하고, 기본 Sampling은 A·B·C 각각에 60%·30%·10%의 선택 확률을 준다.](report-assets/decoding-probability.svg)

![생성 목적에 따른 선택. 같은 출력 재현은 Greedy, 다양한 초안 탐색은 Sampling, 확률 집중은 낮은 Temperature, 후보 제한은 Top-k.](report-assets/decoding-purpose.svg)

낮은 온도는 유력한 표현에 선택을 집중시키고, 높은 온도는 덜 흔한 표현의 선택 확률을 높인다. **답이 사실인지**는 별도로 확인한다. 사실 주장은 공식 자료에 대조하고, 계산 결과는 계산기로 검증할 수 있다.

<details>
<summary>사람의 표현과 모델의 분포는 얼마나 닮았을까?</summary>

검증 리뷰에서 `재미` 뒤에는 49건 중 21건에서 `있`이 왔다. 같은 입력에서 모델의 Greedy는 100회 모두 `도`를 골랐다. 기본 Sampling이 따르는 것은 모델이 추정한 분포다.

![재미와 정말 뒤의 사람 리뷰 빈도, 모델 확률, 전략별 선택 빈도](report-assets/first_token_distribution.png)

</details>

## 나의 결론

![서로 다른 영화 감상에서 GPT가 문맥별 다음 토큰의 확률을 배우고, 샘플링으로 여러 이어쓰기가 나오는 과정](report-assets/from-reviews-to-language.svg)

처음에는 GPT가 가장 정답에 가까운 표현 하나를 배운다고 생각했다. 이번 실험을 통해, 같은 문맥에서도 모델이 여러 후보에 확률을 주고 그중 하나를 고르는 방법에 따라 글이 달라진다는 것을 확인했다.

**저는 AI가 사람들의 표현을 배우면서, 그 안에 담긴 다양한 생각과 관점도 함께 배운다고 생각합니다.**

이상으로 6조 발표를 마칩니다. 감사합니다.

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
