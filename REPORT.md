# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| | | CatIsApple (김다온), HeoJunekang (허준강), ririzu1202 (박정혁) | 각자 `<이름>-LLM` 브랜치에서 직접 구현 |

---

## 1. 전체 흐름

text -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.
대표 tensor 상태는 `python tools/selfcheck.py --day 7 --trace`로 확인할 수 있습니다.

```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (B, T) / (B, T)
-> tok_emb + pos_emb                         (B, T, C)
-> causal multi-head self-attention          (B, H, T, T) -> (B, T, C)
-> TransformerBlock x N                      (B, T, C)
-> final_norm -> out_head                    (B, T, V)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (B, 2)
```

설명:

**화살표마다 왜 필요한가 (Day 1 이해 기준)**

1. **text → UTF-8 bytes / BPE token IDs**: 모델은 글자를 직접 못 다루고 숫자만 계산할 수 있다. 그래서 텍스트를 자주 나오는 조각(token) 단위로 잘라 정수 ID로 바꾼다. byte에서 시작하면 처음 보는 글자도 빠짐없이 표현할 수 있다.
2. **token IDs → next-token Dataset (input, target)**: GPT는 "앞 token들을 보고 바로 다음 token을 맞히는" 문제로 학습한다. 그래서 같은 문장을 한 칸 밀어서 input과 target 쌍을 만든다. 정답 라벨을 따로 달지 않아도 텍스트 자체가 정답이 된다.
3. **(B, T) → tok_emb + pos_emb (B, T, C)**: token ID는 그냥 번호라서 크기나 거리에 의미가 없다. embedding으로 학습 가능한 C차원 벡터로 바꾸고, attention은 순서를 모르기 때문에 위치 정보(pos_emb)를 더해 준다.
4. **→ causal multi-head self-attention**: 각 token이 앞에 나온 token들 중 어디를 얼마나 참고할지 (T, T) 가중치로 정한다. causal mask로 미래 token은 못 보게 막아야 "다음 token 맞히기"가 커닝이 안 된다. head를 여러 개 두면 서로 다른 관계를 동시에 본다.
5. **→ TransformerBlock × N**: attention(token끼리 정보 섞기)과 FeedForward(각 위치에서 정보 가공)를 한 블록으로 묶고 여러 번 쌓아서 더 복잡한 패턴을 잡는다. LayerNorm과 residual 덕분에 깊게 쌓아도 학습이 안정된다. shape은 (B, T, C) 그대로 유지된다.
6. **→ final_norm → out_head (B, T, V)**: 마지막 벡터를 vocab 크기 V의 점수(logits)로 바꾼다. 위치마다 "다음 token이 각 단어일 점수"가 나온다.
7. **→ cross entropy loss / 다음 token 생성**: 학습할 때는 logits를 softmax한 확률이 정답 token에 높게 가도록 cross entropy로 벌점을 준다. 생성할 때는 이 확률에서 다음 token을 하나 골라 뒤에 붙이고 반복한다. 어떻게 고르는지가 아래 관찰한 temperature·top-k 부분이다.
8. **→ out_head 교체 → 마지막 non-pad 위치 logits (B, 2)**: 이미 학습한 언어 표현(backbone)은 재사용하고 출력층만 2클래스로 바꿔 감성 분류에 쓴다. 마지막 token은 causal attention 때문에 문장 전체를 본 유일한 위치라서 그 위치 logits를 쓴다.

### Day 1 메모 — Transformer Explainer 관찰

**본 것**
- 문장을 넣으면 오른쪽에 다음 token 후보와 확률(Probabilities)이 나온다.
- Sampling 방식을 Top-k / Top-p 중에 고를 수 있고, k 슬라이더와 Temperature 슬라이더가 있다.

**바꾼 것**
- Top-k의 k 값을 슬라이더로 바꿔 봤다. (스크린샷: k=23)
- Temperature 값도 올렸다 내렸다 해 봤다.

**달라진 것**
- k=23일 때 확률: John 49.28%, James 15.62%, David 11.65%, Michael 7.09%, K 2.53%, L 1.84%, the 1.25%, J 1.22%, a 1.20%, Daniel 1.13%, Tom 1.10%, 그리고 12번째 Chris부터는 전부 <0.01%.
- k 값에 따라 의미 있는 확률을 가진 단어 개수가 바뀌었다. 그 개수 밖의 단어들은 전부 0%(<0.01%)로 나왔다.
- 후보가 줄어드는 만큼 남은 단어, 특히 1등 단어의 확률이 높아지는 현상을 봤다.
- Temperature는 확률이 여러 단어에 고르게 퍼지느냐, 한쪽에 몰리느냐를 정하는 느낌이었다.

**내 해석**
- 처음엔 신경망(1주차 MNIST)이랑 이어서 "활성화 함수 부분에 차이가 있는 거 아닐까?"라고 생각했다.
- 정리해 보면 top-k와 temperature는 모델 안쪽 층(은닉층의 활성화 함수, 예: GELU/ReLU)이나 학습된 가중치는 건드리지 않는다. 모델이 계산한 logits는 그대로고, 마지막 **logits → softmax → 뽑기** 단계에서 고르는 방식만 바꾼다.
  - Temperature: `softmax(logits / T)`. T < 1이면 점수 차이가 커져서 분포가 뾰족해지고(1등에 몰림), T > 1이면 차이가 줄어서 평평해진다(고르게 퍼짐). T → 0이면 사실상 항상 1등만 고르는 greedy와 같아진다.
  - Top-k: 점수 상위 k개만 남기고 나머지는 잘라서(-inf → 확률 0) 남은 k개 확률을 다시 합이 1이 되게 정규화한다. 그래서 k 밖은 0%가 되고, 빠진 확률만큼이 남은 후보로 나눠져서 John 같은 1등 확률이 올라간다.
- 그래도 내 가설이 완전히 틀린 건 아니다. softmax는 출력층의 활성화 함수라고 볼 수 있어서, "활성화 함수 쪽에서 차이가 난다"는 말은 **출력층 softmax에 들어가는 값(logits/T, 잘린 후보)을 바꾼다**는 의미로는 맞다. 1주차 MNIST에서 Affine → ReLU → Affine → Softmax로 확률을 냈던 마지막 Softmax 단계와 같은 자리다.
- 남은 질문: Top-p는 k 대신 누적 확률 p로 후보 수를 자르는데, 같은 문장에서 top-k와 결과가 어떻게 달라지는지 직접 비교해 보기.

### Day 1 — 스스로 답해 보기

**Q1. 사전 학습과 미세 튜닝은 각각 어떤 데이터로 무엇을 학습하는가?**
사전 학습은 레이블이 없는 대량의 텍스트로 "다음 token 예측"을 학습해서, 언어 전반을 다룰 수 있는 파운데이션 모델(베이스 모델)을 만든다. 미세 튜닝은 그 모델을 가져와서 특정 목표에 맞게 레이블이 달린 작은 데이터셋(예: 감성 분류용 문장+긍정/부정, 지시문+응답)으로 추가 학습하는 단계이고, 이걸로 특정 작업 수행 능력이 올라간다.

**Q2. 레이블 없는 텍스트만으로 사전 학습할 수 있는 이유는 무엇인가?**
텍스트 자체가 정답을 갖고 있기 때문이다(self-supervised). 문장을 token으로 바꾼 뒤 한 칸 밀면, 각 위치의 다음 token이 그대로 target이 된다. 예: input `[나는, 밥을, 먹]` → target `[밥을, 먹, 었다]`. 사람이 레이블을 달지 않아도 데이터에서 레이블이 자동으로 만들어진다. (Day 3의 next-token Dataset이 정확히 이 작업)

**Q3. 인코더 기반 모델(BERT)과 디코더 기반 모델(GPT)은 무엇이 다른가?**
BERT는 문장 중간을 가린 뒤(MLM, masked language model) 앞뒤 문맥을 **양방향**으로 다 보고 가린 단어를 맞힌다. 그래서 문장 이해·분류에 강하다. GPT는 causal mask로 **앞쪽 token만 보는 단방향** 구조이고 다음 token을 맞히도록 학습해서, 왼쪽에서 오른쪽으로 이어 쓰는 생성에 강하다.

**Q4. GPT는 다음 token 예측만 학습하는데 어떻게 긴 문장을 생성하는가?**
다음 token 하나를 예측해서 입력 뒤에 붙이고, 늘어난 입력으로 또 다음 token을 예측하는 걸 반복한다(autoregressive). 이렇게 token이 하나씩 불어나면서 문장이 길어진다. 멈추는 조건은 종료용 특수 토큰(EOS, 예: `<|endoftext|>`)이 나오거나 정해 둔 생성 개수(`max_new_tokens`)를 다 채웠을 때다. 입력 길이가 모델의 context 크기(`block_size`)를 넘으면 멈추는 게 아니라, 앞부분을 잘라 최근 `block_size`개만 넣어서(`idx[:, -block_size:]`) 계속 생성한다.

### Day 2 — 스스로 답해 보기

**Q1. byte token과 BPE merge token의 차이는 무엇인가?**
byte token(ID 4~259)은 byte 값 + 4로 처음부터 고정된 256개 재료다. 0~255 byte를 전부 갖고 있어서 어떤 글자든 표현은 되지만, 혼자서는 뜻이 없다(한글 한 글자는 byte 3개로 쪼개진다). merge token(ID 260~)은 train에서 가장 자주 붙어 나온 pair를 합쳐 새로 만든 조합이고, 펼치면 byte 여러 개다. merge가 하나 생길 때마다 vocab은 1 늘고, 같은 문장을 표현하는 시퀀스는 짧아진다.

**Q2. 한글 한 글자가 3 byte인데 decode 후 원문이 복원되는 이유는 무엇인가?**
merge는 byte를 순서대로 묶기만 하고 바꾸거나 버리지 않는다(무손실). decode는 각 ID의 bytes를 `id_to_token`에서 꺼내 전부 이어 붙인 뒤, 마지막에 한 번만 UTF-8로 해석한다. 그래서 token 경계가 한글 글자 중간에 걸려 있어도 이어 붙이면 원래 byte열이 되고 원문이 복원된다. (token 하나씩 따로 decode하면 깨진다.) `id_to_token`은 학습 때 `vocab[new] = vocab[a] + vocab[b]`로 미리 펼쳐 둔 표라서 decode에는 merges가 필요 없다. merges는 encode할 때 순서대로 다시 적용하는 규칙이다.

**Q3. BPE 학습은 한 번 반복할 때 무엇을 고르고 어디에 기록하며, 언제 멈추는가?**
- 고르기: 현재 ids의 인접 pair 빈도를 세고 가장 많이 나온 pair를 고른다. 동률이면 `(counts[p], -p[0], -p[1])` key로 ID가 작은 pair를 고른다.
- 기록: 새 ID를 `len(id_to_token)`으로 정하고 `id_to_token`, `token_to_id`, `merges` 세 곳에 등록한다. 그리고 ids에 `merge_pair`를 적용해서 그 pair를 새 ID로 바꾼다.
- 멈춤: vocab이 `vocab_size`에 도달하거나, pair가 없거나, 최대 빈도가 2 미만이면 멈춘다.

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

- `get_pair_counts`: `zip(ids, ids[1:])`로 인접 pair를 센다. `[5,5,5]`면 (5,5)가 위치 0, 1에서 겹쳐서 2번으로 센다. 세는 건 겹쳐도 된다.
- `merge_pair`: 반대로 치환은 겹치면 안 된다. 왼쪽부터 보다가 매칭되면 새 ID를 넣고 두 칸 건너뛴다. 그래서 `[5,5,5]`에 (5,5)를 합치면 `[99, 5]`가 된다. 입력 리스트는 건드리지 않고 새 리스트를 만든다.
- `train` 동률 처리: 빈도가 같으면 `key=(counts[p], -p[0], -p[1])`로 ID가 작은 pair를 고른다. 이 규칙이 다르면 merge 순서가 달라져서 제공된 vocab과 결과가 어긋난다. (`"aaabdaaabac"`에서 (260,a)와 (a,b)가 2회 동률 → (a,b) 선택)
- 새 ID = `len(id_to_token)`: 260, 261, ... 순서로 늘어난다. encode는 k번째 merge의 ID를 `260 + k`로 다시 계산하기 때문에, 이 규칙과 merges 순서가 맞아야 한다.
- 멈춤 조건: 최대 빈도가 2 미만이면 멈춘다. 1번만 나온 pair를 합쳐도 길이가 줄지 않고 vocab만 낭비된다.
- 갱신할 곳: `id_to_token`(decode용), `token_to_id`(역방향 사전), `merges`(encode용 규칙) 세 곳 + 학습 중인 `ids`. `id_to_token`이 빠지면 decode가, `merges`가 빠지면 encode가 틀어지고, `token_to_id`는 bytes → ID 역방향 조회라 같이 맞춰 둔다.
- 확인: `tests/test_bpe.py` 17개 통과. 직접 학습한 merges가 `nsmc_bpe_vocab_smoke.json`(40개), `nsmc_bpe_vocab_light.json`(740개)과 순서까지 똑같았다.

### 2.2 Dataset (`GPTDatasetV1`)·Embedding
### 2.3 Attention (single-head, causal multi-head)
### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)
### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`):
- 초기 loss와 `ln(vocab_size)` 비교: ____ vs ____
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):
- tiny-batch overfit: 초기 loss ____ -> 최종 loss ____ (____ step)

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | | | | | |
| Light | 1000 | 64 | | | | | |
| Basic | 3000 | 128 | | | | | |

- 실행 환경 (로컬 CPU / Colab GPU 등):
- loss curve: (이미지 첨부)
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과):
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch):
- 감성 분류 loss, 관찰 정확도, 예측 예시:

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| Day 2 `tests/test_bpe.py` 일부 실패 | `tests/test_bpe.py` 예시 입력 | 테스트 기대값과 출력 불일치 | `bpe.py`의 if 조건 실수 | 조건 수정 후 `pytest tests/test_bpe.py` 17개 통과 |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| AI (Claude) | Day 1: Transformer Explainer에서 top-k·temperature가 확률을 바꾸는 원리, 내 가설(활성화 함수 차이)이 맞는지 개념 질의 | Transformer Explainer에서 k·Temperature 슬라이더를 직접 바꿔 보고 "활성화 함수 차이"라는 가설을 먼저 세움 | k=23에서 12번째 후보부터 <0.01%로 잘리고 1등(John) 확률이 올라가는 것을 화면으로 확인, `softmax(logits/T)`·top-k 재정규화 설명과 맞는지 비교 |
| AI (Claude) | Day 2: 직접 구현한 `bpe.py`(get_pair_counts, merge_pair, train) 점검 요청, selfcheck 질문 3개(byte/merge token 차이, decode 복원 원리, train 한 바퀴) 개념 질의 | HINTS.md는 열지 않고 docstring 예시만 보고 TODO 3개를 먼저 직접 구현, `tests/test_bpe.py` 통과 확인 | `pytest tests/test_bpe.py` 17개 통과, `selfcheck --day 2` 통과. 직접 학습한 merges가 `nsmc_bpe_vocab_smoke.json`(40개)·`light.json`(740개)과 순서까지 일치 |

---

## 7. 회고

- 이해한 개념:
- 남은 질문:
- 다시 구현할 때 확인할 것:
