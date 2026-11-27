# 혼자 채우기 가이드: activations → layers → losses → optimizers → training

이 문서에는 정답 코드가 없습니다. 각 TODO를 채울 때 필요한 **NumPy 연산**, **배열 shape**, **스스로 확인할 질문**만 적었습니다.
막히면 "힌트 단계"를 하나씩만 펼쳐 보세요.

---

## 0. 전체 흐름 먼저 보기

```text
x (N,784) ─Affine1→ (N,H) ─ReLU→ (N,H) ─Affine2→ logits (N,10) ─SoftmaxWithLoss→ loss (스칼라)
dx       ←────────  dout   ←────  dout  ←────────   dout (N,10)  ←──── backward()
                                                        ↓
                                     model.grads → optimizer.update(params, grads)
```

- forward는 값을 앞으로 계산하면서 **backward에 쓸 재료를 저장**합니다 (`self.mask`, `self.x`, `self.y_prob`).
- backward는 "출력 gradient(dout)"를 받아 "입력 gradient(dx)"를 돌려줍니다. 받은 `dout`의 shape는 그 층 forward 출력의 shape와 같습니다.
- 구현 순서는 파일 순서와 같습니다. 앞 파일이 통과해야 뒤 파일 테스트가 의미가 있습니다.

| 순서 | 파일 | 구현 대상 | 테스트 |
|---|---|---|---|
| 1 | `src/activations.py` | `ReLU.forward`, `ReLU.backward` | `pytest tests/test_relu.py -v` |
| 2 | `src/layers.py` | `Affine.forward`, `Affine.backward` | `pytest tests/test_affine.py -v` |
| 3 | `src/losses.py` | `SoftmaxWithLoss.forward`, `.backward` | `pytest tests/test_softmax_with_loss.py -v` |
| 4 | 1~3 종합 | (구현 없음, 검사만) | `pytest tests/test_gradient_check.py -v` |
| 5 | `src/optimizers.py` | `SGD.update` | `pytest tests/test_sgd.py -v` |
| 6 | `src/training.py` | `train()`의 TODO 1~4 | `pytest tests/test_training_smoke.py -v` |

---

## 1. 미리 익혀 둘 NumPy 연산

아래 연산을 Python REPL에서 작은 배열로 먼저 실험해 보세요. 이 과제에 필요한 연산은 거의 다 여기에 있습니다.

| 연산 | 예시 | 어디서 쓰나 | 직접 확인할 것 |
|---|---|---|---|
| 불리언 마스크(boolean mask) | `m = (a <= 0)` | ReLU | `m.dtype`, `m.shape`는? |
| 마스크로 대입 | `b[m] = 0` | ReLU | `a`도 바뀌는가? |
| 복사(copy) | `b = a.copy()` | ReLU, Softmax backward | `b = a`와 무엇이 다른가? |
| 행렬곱(matmul) | `A @ B` | Affine | `(2,3) @ (3,4)`의 결과 shape |
| 전치(transpose) | `A.T` | Affine backward | `(2,3).T`의 shape |
| 브로드캐스팅(broadcasting) | `(4,3) + (3,)` | Affine bias | `(3,)`가 어떻게 4행에 퍼지나 |
| 축 방향 합(sum along axis) | `A.sum(axis=0)` | Affine `db` | `axis=0`과 `axis=1` 결과 shape 차이 |
| 차원 유지(keepdims) | `A.max(axis=1, keepdims=True)` | Softmax | `keepdims` 없을 때 `A - ...`가 왜 깨지나 |
| 지수·로그 | `np.exp`, `np.log` | Softmax, Cross Entropy | `np.exp(1000)`은? |
| 값 자르기(clip) | `np.clip(p, 1e-7, 1.0)` | Cross Entropy | `log(0)`을 피하는 이유 |
| 팬시 인덱싱(fancy indexing) | `P[np.arange(N), y]` | Softmax 정답 확률 | 결과 shape는 `(N,)`인가 |
| 제자리 연산(in-place) | `a -= 0.1 * g` | SGD | `id(a)`가 바뀌는가? |

자가 실험 예:

```python
import numpy as np
a = np.array([[1., -2.], [-3., 4.]])
b = a            # 실험 1
c = a.copy()     # 실험 2
b[0, 0] = 99
print(a, c)      # a는 바뀌었나? c는?
```

---

## 2. `src/activations.py` — ReLU

**하는 일:** `y = max(0, x)`.

### forward
- 저장할 것: 어느 위치가 막혔는지 (`x <= 0`)를 `self.mask`에.
- 반환할 것: `x`와 shape가 같은 배열. **입력 `x`를 직접 바꾸면 안 됩니다** (docstring 주의 문구).

<details><summary>힌트 단계</summary>

1. 마스크는 비교 연산 한 번으로 만들어집니다.
2. 반환용 배열은 `x`를 복사한 뒤 마스크 위치에 0을 대입합니다.
</details>

### backward
- ReLU의 미분: x > 0이면 1, 아니면 0.
- 그래서 `dout`에서 **forward 때 막힌 위치만 0으로** 만들면 됩니다.

### 스스로 답할 질문
- 왜 forward에서 만든 mask를 backward에서 그대로 쓸 수 있나요?
- `x == 0`인 위치의 gradient를 0으로 두는 것은 수학적으로 어떤 선택인가요?
- backward에서도 `dout`을 복사해야 할까요? 복사하지 않으면 무엇이 바뀌나요?

---

## 3. `src/layers.py` — Affine (`y = x @ W + b`)

### shape 표 (먼저 종이에 채워 보세요)

| 기호 | shape | 비고 |
|---|---|---|
| `x` | `(N, D)` | 예: `(4, 784)` |
| `W` | `(D, M)` | 예: `(784, 128)` |
| `b` | `(M,)` | |
| `y`, `dout` | `(N, M)` | |
| `dW` | ? | `W`와 같아야 함 |
| `db` | ? | `b`와 같아야 함 |
| `dx` | ? | `x`와 같아야 함 |

### forward
- 저장할 것: `self.x` (backward에서 `dW` 계산에 필요).
- 반환: `x @ W + b`. `b`는 브로드캐스팅으로 모든 행에 더해집니다.

### backward — shape 맞추기 퍼즐로 풀기
결과 shape만 알면 식이 거의 하나로 정해집니다.

- `dW`는 `(D, M)`이어야 합니다. 가진 재료는 `x (N,D)`, `dout (N,M)`. 어떻게 곱해야 `(D,M)`이 나올까요?
- `dx`는 `(N, D)`여야 합니다. 가진 재료는 `dout (N,M)`, `W (D,M)`.
- `db`는 `(M,)`이어야 합니다. bias는 N개 샘플 모두에 같은 값이 더해졌으므로 gradient는 **배치 방향으로 합칩니다**.

<details><summary>힌트 단계</summary>

1. 행렬곱에서 안쪽 차원이 맞아야 합니다. `(D,N) @ (N,M) = (D,M)`.
2. `(D,N)`은 `x`를 전치하면 나옵니다.
3. 배치 방향은 `axis=0`입니다.
</details>

### 함정
- `self.dW = ...`로 **새로 대입하는 것은 괜찮습니다** (gradient는 매번 새로 계산하는 값). 반대로 `self.W`를 새 배열로 바꾸면 안 됩니다. 이유는 5장 SGD에서 다룹니다.

### 스스로 답할 질문
- `db`를 평균이 아니라 **합**으로 구하는 이유는? (힌트: 배치 평균은 이미 어디서 했나요?)
- `x`를 저장하지 않으면 backward에서 무엇을 계산할 수 없나요?

---

## 4. `src/losses.py` — SoftmaxWithLoss

### forward 순서 (docstring 1~4와 같음)
1. 각 행에서 그 행의 최댓값을 뺍니다. → `keepdims=True`가 필요합니다.
2. `exp` 후 **행 방향 합**으로 나눠 확률을 만듭니다. 각 행 합 = 1.
3. 확률을 `self.y_prob`, 정답을 `self.y_true`에 저장합니다.
4. 정답 클래스 확률만 골라 `-log`를 하고 배치 평균을 냅니다.
   - 정답 확률 고르기: `y_prob[np.arange(N), y_true]`
   - `log(0)` 방지는 **`np.clip`으로 하한을 둡니다**. `+1e-7`로 더하면 gradient check가 실패할 수 있다고 docstring에 적혀 있습니다.

### backward 순서
1. `self.y_prob`를 복사합니다.
2. 각 샘플의 정답 위치에서 1을 뺍니다. (팬시 인덱싱을 대입에 씁니다)
3. `N`으로 나눕니다.

### 자가 검증 숫자
- logits가 모두 0이면 loss = ln(10) ≈ 2.3026 (docstring 값).
- backward 결과의 전체 합은 0에 가까워야 합니다.

### 스스로 답할 질문
- 최댓값을 빼도 softmax 결과가 같은 이유는? (분자와 분모에 같은 `exp(-c)`가 곱해집니다)
- backward 결과 각 행의 합이 0인 이유는? (확률 합 1, 정답 one-hot 합 1)
- backward에서 `N`으로 나누는 것을 빼면 학습률 관점에서 무엇이 달라지나요?

---

## 5. 중간 점검 — gradient check

ReLU, Affine, SoftmaxWithLoss를 다 채웠다면 수치 미분과 비교합니다.

```powershell
pytest tests/test_gradient_check.py -v
```

- `src/training.py`의 `gradient_check`(제공 코드)가 `(loss(p+eps) - loss(p-eps)) / (2*eps)`와 backward 값을 비교합니다. 허용 상대 오차는 `1e-6`입니다.
- 실패하면 출력에 찍힌 파라미터 이름(`W1`, `b2` 등)을 보고 해당 층의 backward를 다시 확인하세요.
  - `b*`만 틀림 → `db`의 합 방향
  - `W*`가 전부 틀림 → `dW`의 전치 위치, 또는 Softmax backward의 `/N`
  - 오차가 `1e-5` 수준 → `np.clip` 대신 `+1e-7`을 쓰지 않았는지

---

## 6. `src/optimizers.py` — SGD

**하는 일:** 모든 key에 대해 `param ← param - lr * grad`.

### 핵심 규칙: 제자리(in-place) 갱신
`Affine.W`와 `model.params["W1"]`은 **같은 배열 객체**입니다.

```python
params[key] = params[key] - lr * grads[key]   # 새 배열을 만들어 dict만 바꿈 → Affine은 옛 배열을 계속 봄
```

이렇게 쓰면 에러는 안 나지만 loss가 줄지 않습니다. 배열 **내용**을 바꾸는 연산자를 쓰세요.

### 스스로 실험
```python
import numpy as np
p = np.ones(3); alias = p
p = p - 0.1          # 실험 1: alias는?
p = np.ones(3); alias = p
p -= 0.1             # 실험 2: alias는?
```

### 스스로 답할 질문
- 왜 `-=`는 같은 객체를 유지하고 `p = p - ...`는 새 객체를 만드나요?
- `Adam.update`(제공 코드) 마지막 줄은 어떤 방식으로 갱신하나요? 같은 규칙을 지키나요?

---

## 7. `src/training.py` — train()의 TODO 1~4

먼저 `raise NotImplementedError("train()의 TODO 1~4를 구현하세요.")` 줄을 지웁니다.

| TODO | 단계 | 쓸 객체와 메서드 | 결과 |
|---|---|---|---|
| 1 | Forward | `model.forward(x_batch, train=True)` | `logits (N,10)` |
| 2 | Loss | `criterion.forward(logits, y_batch)` | `loss` 스칼라 |
| 3 | Backward | `criterion.backward()` → 그 결과를 `model.backward(...)`에 | `model.grads` 채워짐 |
| 4 | Update | `optimizer.update(model.params, model.grads)` | params 제자리 갱신 |

- 각 TODO는 한 줄로 끝납니다. 다른 줄(반복문, `batch_losses.append`)은 건드리지 않습니다.
- `model.forward`, `model.backward`는 `src/network.py`의 `TwoLayerNet`에 이미 있습니다. 한 번 읽어 보면 층이 어떤 순서로 호출되는지 보입니다.

### 스스로 답할 질문
- TODO 3과 4의 순서를 바꾸면 무슨 일이 생기나요?
- `criterion.backward()`가 인자를 받지 않아도 되는 이유는?
- epoch마다 loss가 줄지 않는다면 1순위로 의심할 곳은? (6장)

---

## 8. 최종 확인

```powershell
pytest tests/ -v
```

```powershell
python tools/selfcheck.py
```

- 테스트가 `skipped`로 나오면 통과가 아닙니다. 이유(예: `data/mnist.npz` 없음 → `python download_mnist.py`)를 확인하세요.
- 막힌 지점과 해결 과정은 `LEARNING_LOG.md`에 적어 두면 `REPORT.md` 작성이 쉬워집니다.

---

## 막혔을 때 체크리스트

- [ ] 반환 배열의 shape를 `print(x.shape)`로 찍어 봤나?
- [ ] forward에서 저장한 값(`self.mask`, `self.x`, `self.y_prob`)을 backward에서 썼나?
- [ ] 입력이나 저장한 배열을 실수로 직접 바꾸지 않았나? (`copy`)
- [ ] `axis`와 `keepdims`를 맞게 줬나?
- [ ] SGD에서 `-=`를 썼나?
