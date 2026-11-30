# 🧠 NumPy 2층 신경망으로 손글씨 숫자 인식 (MNIST Lab)

> 딥러닝 프레임워크 없이 순수 NumPy로 `Forward → Loss → Backward → Update`를 직접 구현하고,
> 단위 테스트 · `print()` shape 추적 · 수치 미분(`gradient_check`)으로 검증한 기록입니다.
> 완성된 코드보다 **"어디서 틀렸고, 무엇을 확인해서 고쳤는가"** 에 무게를 뒀습니다.

---

> [!NOTE]
> ## 1. 무엇을 만들었나

28×28(=784) 손글씨 이미지를 0~9로 분류하는 2층 신경망입니다. 
직접 구현한 곳은 8곳(`Affine`·`ReLU`·`SoftmaxWithLoss`의 forward와 backward, `SGD.update`, `train()`의 4단계 연결)이고 나머지는 제공 코드입니다.

**방식**: TODO 작성 → `pytest` 실패 확인 → 에러 메시지로 가설 → 수정 → 재실행. 미니배치마다 아래 네 단계를 순서대로 반복합니다.

```text
Forward → Loss → Backward → Update
```

### 입력층 · 은닉층 · 출력층이 코드의 어디인가

```text
  입력층 (B, 784)          은닉층 (B, H)                 출력층 (B, 10)
 ┌──────────────┐   ┌───────────────────────┐   ┌──────────────────────────────┐
 │ x_batch      │──▶│ Affine1: x @ W1 + b1  │──▶│ Affine2: h @ W2 + b2 → logits│
 │ data.py      │   │   layers.py           │   │   layers.py                  │
 │ reshape(-1,  │   │ ReLU: a[mask] = 0     │   │ SoftmaxWithLoss → loss ()    │
 │   784)/255   │   │   activations.py      │   │   losses.py                  │
 └──────────────┘   └───────────────────────┘   └──────────────────────────────┘
        ◀──── dx (B,784) ◀──── dx (B,H) ◀──── dlogits (B,10) ◀──── backward
```

> 8곳 중 오래 막힌 곳은 세 군데였습니다.
> - **출력층 · Softmax backward**: 공식을 배열의 어디까지 적용하는지 (→ 7번 #1, #2, #4)
> - **은닉층 · Affine backward**: shape을 맞추려다 계산 대신 크기만 다룸 (→ 7번 #7)
> - **업데이트 · SGD**: 값은 맞는데 레이어에 반영되지 않음 (→ 4번 표, `-=` 제자리 갱신)

---

## 2. 프로젝트 구조

```text
mnist-lab/
├── src/
│   ├── layers.py        Affine (forward·backward 직접 구현), BatchNorm, Dropout
│   ├── activations.py   ReLU (forward·backward 직접 구현)
│   ├── losses.py        SoftmaxWithLoss (forward·backward 직접 구현)
│   ├── optimizers.py    SGD.update (직접 구현), Adam
│   ├── training.py      train() 4단계 연결 (직접 구현), gradient_check, evaluate
│   ├── network.py       TwoLayerNet: 레이어 조립, grads 수집
│   └── data.py          MNIST 불러오기, 0~1 정규화
├── tests/               pytest 36개
├── tools/selfcheck.py   forward shape 추적
└── mnist_lab.ipynb      Day 1~3 실습 노트북
```

직접 구현한 곳은 8곳이고, 나머지(`network.py`, `data.py`, BatchNorm, Dropout, Adam, `gradient_check`)는 제공 코드입니다.

---

## 3. 실행 방법

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest tests -q          # 전체 테스트
.venv\Scripts\python.exe tools\selfcheck.py --all     # forward shape 추적
```

MNIST 데이터는 처음 실행할 때 `data/mnist.npz`로 자동으로 내려받습니다.

---

## 4. 구현 내용

| 파일 | 함수 | forward | backward | 핵심 |
| --- | --- | --- | --- | --- |
| `layers.py` | `Affine` | `y = x @ W + b`, `self.x` 저장 | `dW = x.T @ dout`, `db = sum(dout, axis=0)`, `dx = dout @ W.T` | 결과 shape이 원래 변수와 같도록 `.T` 위치를 정함 |
| `activations.py` | `ReLU` | `mask = x <= 0`, `a[mask] = 0` | `dx = dout.copy()`, `dx[mask] = 0` | forward의 mask를 그대로 재사용 |
| `losses.py` | `SoftmaxWithLoss` | max-shift → softmax → `np.clip` → 평균 CE | `(확률 − one-hot) / N` | 오버플로우와 `log(0)` 방지, 행 합 0 |
| `optimizers.py` | `SGD.update` | - | `params[key] -= lr * grads[key]` | 레이어와 배열을 공유하므로 제자리 갱신 |
| `training.py` | `train()` | `model.forward` → `criterion.forward` | `criterion.backward` → `model.backward` → `optimizer.update` | 미니배치마다 4단계 반복 |

**파라미터 수** = `784·H + H + H·10 + 10` → `H=128`이면 **101,770**개 (`evaluate()` 반환값과 일치)

**반드시 성립해야 하는 조건**
- `dW.shape == W.shape`, `db.shape == b.shape`, `dx.shape == x.shape`
- `y_prob`의 각 행 합은 `1.0`, `dlogits`의 각 행 합은 `0`
- `loss`는 `shape ()`인 스칼라

---

## 5. 검증 결과

*(2026-11-30 직접 실행)*

| 검증 | 실행 조건 | 결과 | 확인한 것 |
| --- | --- | --- | --- |
| 전체 테스트 | `pytest tests -q` | **36 passed** (0.89s) | 전체 불변조건 |
| Gradient Check | `gradient_check(model, criterion, x, y)`, `B=2`, `H=16` | 통과, 최대 상대 오차 `0.00e+00` (기준 `1e-06`) | backward가 수치 미분과 일치 |
| Synthetic Smoke | `test_training_smoke.py` | 6개 모두 통과 (36 passed에 포함) | 네 단계 연결과 parameter 변화 |
| `selfcheck --all` | `python tools/selfcheck.py --all` | `(2, 784) → (2, 16) → (2, 16) → (2, 10)` | forward shape 흐름 |
| 초기 loss | 무작위 입력 `B=2`, 학습 전 모델 | `2.1833` | `ln 10 ≈ 2.3026` 근처인지 (모든 logits가 같을 때의 `ln 10` 정확값 검사는 테스트가 담당) |

---

## 6. 학습 결과 (MNIST)

| 항목 | 값 |
| --- | --- |
| hidden size / batch size | 128 / 128 |
| optimizer / learning rate | SGD, 0.1 |
| epochs | 10 |
| 첫 epoch loss → 마지막 epoch loss | 0.4561 → 0.0903 |
| 테스트 정확도 | **97.05%** (10,000장) |
| 학습 시간 | 약 6~7초 |

![테스트 이미지 앞 20장 예측 결과](images/digits_예측.png)

테스트 이미지 앞 20장 중 19장을 맞혔고, 9번째 이미지의 5를 6으로 읽었습니다. 학습 전에는 대부분을 2로 예측했습니다. 정확도는 관찰값이며 과제 통과 기준이 아닙니다.

---

> [!NOTE]
> ## 7. 트러블슈팅 / 오답노트

|   # | 구현               | 처음 한 실수                           | 증상                                                                | 해결                                            |
| --: | ---------------- | --------------------------------- | ----------------------------------------------------------------- | --------------------------------------------- |
|   1 | Softmax backward | `-= 1`을 배열 **전체**에 적용             | 행 합이 0이 아니라 **-9**                                                | `dx[np.arange(N), self.y_true] -= 1`          |
|   2 | Softmax backward | `/ shifted`로 나눔                   | `divide by zero` 경고 7개                                            | 나눗셈 제거 (공식에 없음)                               |
|   4 | Softmax backward | `N = (y_prob * exp) + shifted`    | **16 → 15 passed** / 36 (경고 7 → 0, 새 실패: 실제 -2.0, 기대 -0.5)                             | 배치 크기(행 개수)로 나눔                               |
|   5 | ReLU backward    | 없는 `self.dx` 사용                   | `AttributeError: 'ReLU' object has no attribute 'dx'`             | `dx = dout.copy()`, `dx[self.mask] = 0`       |
|   7 | Affine backward  | `np.shape(self.x, do)`를 계산 함수로 호출 | `TypeError: shape() takes 1 positional argument but 2 were given` | `@`, `.T`, `.sum(axis=0)`로 계산                 |

**#1을 그렇게 쓴 이유**: docstring의 "정답 클래스 위치에서 1을 뺍니다"에서 "1을 뺀다"만 보고, 가장 짧게 풀려고 배열 전체에서 뺐습니다. "정답 클래스 위치"라는 적용 범위를 놓친 것입니다. 정답 칸만 1을 빼야 확률 합 1에서 1을 뺀 행 합이 0이 됩니다. 전체 10칸에서 빼면 1 − 10 = **−9**가 됩니다.

**Softmax backward 코드 변화** (`git show <커밋>:src/losses.py`에서 꺼낸 원본)

```python
# ① 94c06b8 "dav2 진행중" (11-27 20:58) → 경고 7개, 16/36 passed
copy_prob = self.y_prob.copy()
shifted = copy_prob - copy_prob.max(axis = 1, keepdims = True)   # forward를 다시 계산
exp = np.exp(shifted)
y_prob = exp / exp.sum(axis = 1, keepdims = True)
dx = (y_prob / shifted) -1                                        # #2: 0으로 나누기, #1: 전체 칸에서 1 빼기

# ② cb368f2 "위험 요소 7제거 하지만 패스 -1" (11-27 22:52) → 경고 0개, 15/36 passed
N = (y_prob * exp) + shifted                                      # #4: 배치 크기가 아닌 배열
dx = (y_prob - exp) / N

# ③ 현재 → Softmax backward 5개 통과
dx = self.y_prob.copy()               # 1) forward가 저장한 확률을 복사 (softmax 재계산 없음)
N = dx.shape[0]                       # 3) 배치 크기 = 행 수
dx[np.arange(N), self.y_true] -= 1    # 2) 정답 칸에서만 1 빼기
return dx / N                         # 3) 배치 크기로 나누기
```

| | ① | ② | ③ 현재 |
| --- | --- | --- | --- |
| softmax 재계산 | 함 | 함 | 안 함 (`self.y_prob` 사용) |
| 1 빼는 곳 | 전체 칸 | 빼지 않음 | 정답 칸만 |
| 나누는 값 | `shifted` (0 포함) | 배열 `N` | 배치 크기 `dx.shape[0]` |
| 경고 | 7개 | 0개 | 0개 |

8번 표에서는 #1, #2, #4를 패턴 ③(공식의 적용 범위)으로 묶었지만, ①과 ②에는 패턴 ②(forward가 저장한 값을 확인하지 않음)도 겹칩니다. `self.y_prob`가 이미 확률이라는 것을 확인했다면 backward에 `shifted`와 `exp`가 들어올 이유가 없었습니다.

**Softmax backward `dx` 출력 변화** (같은 입력을 커밋별 코드로 다시 실행: 시도 1 = #2, 시도 2 = #4)

![Softmax backward dx 출력: 시도 1 → 시도 2 → 최종](images/softmax_backward_시도비교.svg)

**Affine backward에서 `.T`를 붙일 곳** (#7 해결: `np.shape` 대신 shape 규칙으로 고름)

![Affine backward shape 퍼즐: dW, dx, db](images/affine_backward_shape.svg)

### 7-1. 경고 7개는 어디서 나왔고, 왜 통과가 하나 줄었나

- **경고 7개의 원인**: `shifted = logits - max`라서 각 행의 최댓값 자리는 항상 0입니다.
- 그래서 `y_prob / shifted`는 행마다 0으로 나누기가 되고, NumPy가 `RuntimeWarning: divide by zero`를 냅니다. backward를 부르는 테스트마다 경고가 쌓여 pytest 요약에 7개로 모였습니다. `/ shifted`를 지우자 경고도 사라졌습니다.
- **통과가 16 → 15로 줄어든 원인**: 이전 코드는 틀린 값을 냈지만 느슨한 검사(shape만 보는 검사 등) 하나를 우연히 통과했습니다.
- 수정 후의 `N = (y_prob * exp) + shifted`도 올바른 gradient가 아니어서 값 검사 테스트 `test_backward_divides_by_batch_size`가 제대로 실패했습니다. 새 버그가 생긴 것이 아니라 가려져 있던 오답이 드러난 것입니다.
- 마지막으로 정답 속성 이름이 `self.y_true`인 것을 확인하고 Softmax backward 5개가 모두 통과했습니다(36개 중 **18 passed**).

### 내 예측이 틀렸던 순간

4차 기록에 "smoke 테스트는 레이어 backward만 고치면 통과한다"고 적었는데, 7차 실행에서 `NotImplementedError: train()의 TODO 1~4를 구현하세요.`가 나왔습니다. 
경고 7개도 처음에는 원인을 짐작만 했고, 코드를 지운 뒤 경고가 사라진 것으로 확인했습니다. **추정과 관측을 구분해서 적어야 한다**는 것을 이때 배웠습니다.

---

> [!NOTE]
> ## 8. 내 실수 패턴 돌아보기

| 패턴 | 해당 오답 | 다음에 지킬 규칙 |
| --- | --- | --- |
| **① shape 맞추기를 코드로 만드는 일로 착각** | #7 | shape는 종이에서 맞추고, 코드는 `@`, `.T`, `.sum`만 쓴다 |
| **② forward가 저장한 값을 확인하지 않음** | #5 | backward 전에 forward의 `self.` 목록부터 읽는다 |
| **③ 공식의 적용 범위·호출 대상을 잘못 옮김** | #1, #2, #4 | "누가 / 무엇을 / 인자"를 먼저 적는다 |

---

## 9. 배운 점

1. **Shape 기반 사고** — `dW.shape == W.shape`만 잡으면 전치와 곱셈 순서가 하나로 정해집니다.
2. **저장한 값만 backward에서 쓸 수 있다** — forward가 `self`에 남긴 재료(`self.x`, `self.mask`, `self.y_prob`)만 backward가 씁니다.
3. **수학식 ≠ 구현** — max-shift, `np.clip`, `-=` 제자리 갱신처럼 식에 보이지 않는 규칙이 있습니다.
4. **추정과 관측을 구분하기** — 통과가 줄어든 것(16 → 15)이 퇴보가 아니라 가려진 오류가 드러난 것일 수 있습니다.

**작은 발견들**
- NumPy 출력에서 `0.` 뒤 공백은 가장 긴 숫자(`0.16556627`, 10글자)에 열을 맞추는 `repr` 규칙이며, 값에는 영향이 없습니다.
- `seed = 0`은 무작위 초기화를 고정해 재현하기 위한 값, `verbose = False`는 진행 출력을 끄는 옵션입니다.

---

> [!NOTE]
> ## 10. PyTorch · LLM으로 이어지는 관점

| 직접 구현한 것 | PyTorch | 연결 |
| --- | --- | --- |
| `model.forward(x, train=True)` | `model.train(); model(x)` | BatchNorm·Dropout 동작 모드 |
| `criterion.backward()` + `model.backward(dout)` | `loss.backward()` | autograd도 순전파 중간값을 저장했다가 꺼내 씀 |
| `optimizer.update(model.params, model.grads)` | `optimizer.step()` | 제자리 갱신 |
| `model.predict(x)` | `model.eval()` + `torch.no_grad()` | 중간값을 저장하지 않아 메모리 절약 |

- `Affine → ReLU → Affine`은 트랜스포머 블록의 Feed-Forward Network(FFN)와 같은 모양이고, Softmax + Cross Entropy는 LLM의 다음 토큰 예측 손실과 같은 구조입니다.

---

> [!NOTE]
> ## 11. AI 활용 기록

AI는 **수식·shape 설명, NumPy API 확인, 내 코드의 에러 메시지 해석**에만 썼고, 받은 설명은 단위 테스트나 `print()`로 다시 확인했습니다.

```text
TODO 작성 → 테스트 실패 → AI에게 이해 못한 개념이나 방향성 요청 → 내 코드로 수정 → pytest 재실행 → LEARNING_LOG 기록
```

| 날짜 | AI에게 받은 것 | 검증 방법 |
| --- | --- | --- |
| 11-27 | `-=`가 모든 칸에 적용되는 원인, fancy indexing | `pytest` 재실행 → Softmax backward 5/5, 18/36 |
| 11-28 | ReLU backward, Affine backward의 shape 규칙과 `.T`의 뜻 | `pytest` 재실행 → ReLU backward 2/2, 20/36 |
| 11-29 | `np.shape`를 계산에 쓰면 안 되는 이유, `-=` 제자리 갱신, `train()` 4단계 호출 순서 | `pytest` 재실행 → 26 → 30 → 36/36 |
