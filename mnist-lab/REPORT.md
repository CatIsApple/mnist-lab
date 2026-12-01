# REPORT - NumPy 신경망으로 손글씨 숫자 인식

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

## 0. 팀 정보

| 반   | 팀명  | 팀원  | 구현·리뷰 방식        |
| --- | --- | --- | --------------- |
| 301 | 6   | 박정혁 | 출력(print(),비교문) |
| 301 | 6   | 허준강 |    |
| 301 | 6   | 김다온 |    |



## 1. 전체 학습 흐름

실제 실행한 batch의 shape를 채우세요.

```text
x_batch                       (2, 784)
-> Affine 1                   (2, 16)
-> ReLU                       (2, 16)
-> Affine 2 / logits          (2, 10)
-> SoftmaxWithLoss            scalar  ()

loss
-> dlogits                    (2, 10)
-> Affine 2 backward          dW2 (16, 10) / db2(10, ) / dx(2, 16)
-> ReLU backward              (2, 16)
-> Affine 1 backward          dW1(784, 16) / db1(16, ) / dx(2, 784)
-> optimizer update           {'W1': (784, 16), 'b1': (16,), 'W2': (16, 10), 'b2': (10,)}
```

`Forward -> Loss -> Backward -> Update`가 이 순서여야 하는 이유를 설명하세요.
->각 단계가 앞 단계의 결과를 재료로 쓰기 때문입니다.

## 2. 핵심 구현

### 2.1 Affine

- `x @ W + b`에서 각 배열의 shape:x(N, 784), W1(784, H), b1(H, ) 
- `dW = x.T @ dout`이 되는 이유:(N, 784)를 .T로 돌리고 N을 @가 곱해서 더하는데 사용하기 때문
- `db`를 batch 방향으로 합산하는 이유:shape가 달라서 맞추려면 batch방향으로 더해야해서
- forward 입력을 저장해야 하는 이유:x를 backward에서 사용해야되기때문

### 2.2 ReLU

- forward에서 저장한 mask: self.mask 를 (x <= 0)로 한번 걸렀기에 True
- backward에서 gradient가 0이 되는 위치와 이유:max(0, x)인 x가 0이하면 항상 출력이 0이어서

### 2.3 SoftmaxWithLoss

- logits와 확률의 차이:범위 제한이 없고 음수도 되는게 logits이고 확률은 0~1만 있다.
- max-shift를 적용한 이유:오버플로우로 inf가 되는걸 방지하기 위해서이며 빼더라도 그대로이기에.
- 모든 logits가 같을 때 loss가 `ln(10)`인 이유:logits가 모두 같으면 10칸 확률이 전부 1/10이 되어 같아지기에
- gradient가 `(확률 - 정답 one-hot) / batch_size`가 되는 의미:예측 확률과 정답의 차이. 정답 칸은 올리고(1) 오답 칸은 내리는(0) 방향이어서

### 2.4 SGD와 학습 루프

- gradient 반대 방향으로 이동하는 이유:loss를 줄어들게하기 위해
- 파라미터를 제자리에서 갱신해야 하는 이유:새 배열을 만들어도 레이어가 공유된 배열의 예전 값만 쓰기에. 그 배열을 직접 고친다.
- 한 미니배치에서 실행한 네 단계:logits = model.forward(x_batch, train=True) → loss = criterion.forward(logits, y_batch) → dout = criterion.backward(), model.backward(dout) → optimizer.update(model.params, model.grads)


## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | 각 함수 | 28 passed (affine·relu·softmax·sgd) | 값과 shape |
| 초기 loss | `ln(10)`과 비교 | 2.4359 (ln(10)=2.3026) | 출력층 forward |
| gradient check | 최대 상대 오차 | True, 0.0 (허용 1e-6) | backward 수학적 일치 |
| 학습 Smoke | 인공 데이터 | 1.650 -> 0.007, 모든 파라미터 변화 True | 네 단계 연결과 parameter 변화 |
| 전체 테스트 | `pytest tests/ -v` | 36 passed | 전체 불변조건 |

인공 데이터 정확도 검사는 학습 연결을 확인하는 테스트일 뿐 MNIST 성능 목표가 아닙니다.

## 4. MNIST 실행 관찰

| 항목                        | 값         |
| ------------------------- | --------- |
| hidden size               | 128       |
| optimizer / learning rate | SGD / 0.1 |
| epochs / batch size       | 10/128    |
| 파라미터 수                    | 101770    |
| 첫 epoch loss              | 0.4561    |
| 마지막 epoch loss            | 0.0903    |
| 관찰한 정확도                   | 97.05     |
| 실행 시간                     | 6.5       |


정확도는 실행 상태를 관찰하기 위한 값이며 제출 통과 기준이 아닙니다. 학습 전후 예측이 어떻게 달라졌는지 한두 문장으로 적으세요.

->학습 전에는 대부분의 이미지를 2로 예측했지만, 학습 후에는 테스트 이미지 앞 20장 중 19장을 맞혔습니다. 틀린 1장은 9번째 이미지의 5를 6으로 읽은 것입니다.

## 5. 오류와 해결 과정
제대로 숙지하지 않고 작성부터 해서 생긴 오류와 
한가지 방향으로 밖에 생각하지 못 했던 점.

| 증상                                                                     | 처음 세운 가설                      | 확인한 최소 입력                                 | 실제 원인                                                 | 수정 후 검증                                                              |
| ---------------------------------------------------------------------- | ----------------------------- | ----------------------------------------- | ----------------------------------------------------- | -------------------------------------------------------------------- |
| `ModuleNotFoundError: No module named 'layers'`                        | 설치가 덜 됐다                      | `from layers import Affine` 한 줄           | `src/`가 모듈 검색 경로에 없음. pytest는 `conftest.py`가 경로를 넣어 줌 | `sys.path.insert(0, "src")` 후 import 성공                              |
| ReLU.forward `ValueError: truth value ... ambiguous`                   | 비교 조건을 if로 쓰면 된다              | `x = [[-2, 0.5]]`                         | 배열 비교 결과는 True/False 여러 개라 if 하나로 판단 불가               | 마스크 `a[self.mask] = 0`으로 바꿔 3/3 통과                                   |
| Softmax.forward `TypeError: 'numpy.ufunc' object is not subscriptable` | 식 순서가 틀렸다                     | `np.exp[...]` 한 줄                         | 함수 호출에 `[ ]`를 씀. 함수는 `( )`                            | `logits=[[1,2,3],[0,0,0]]`, `y=[2,0]` → loss 0.7531 (손계산 일치), 6/6 통과 |
| Softmax.backward 행 합이 0이 아님, `divide by zero` 경고                       | 1을 빼는 방향이 반대다                 | `test_backward_sums_to_zero`              | `-= 1`이 10칸 모두에 적용됨, `/ shifted`로 0으로 나눔              | `dx[np.arange(N), y_true] -= 1` 후 `/ N`, 5/5 통과                      |
| Affine.backward `'tuple' object has no attribute 'shape'`              | shape을 맞추라니 `np.shape`를 써야 한다 | `Affine(randn(3,2), zeros(2))`, x `(4,3)` | `( , )` 튜플과 `np.shape()`는 크기만 주고 값을 버림                | `self.x.T @ dout`, `dout @ self.W.T`로 4/4 통과                         |
| SGD.update 값 테스트 실패                                                    | `-=`로 바꾸면 끝                   | `W=[[1,2],[3,4]]`, grad 1, lr 0.1         | `-= params[key] + ...`로 자기 자신을 한 번 더 뺌 (1 → -0.1)     | 오른쪽에 `self.lr * grads[key]`만 남겨 SGD 테스트 통과                           |
| `train()` 호출 오류                                                        | model이 손실도 계산한다               | TODO 2~4 각 한 줄(이해를 못했음)                   | 손실은 `criterion` 담당. `model.params`는 함수가 아니라 dict      | 전체 `pytest tests/` 36 passed                                         |

## 6. 참고와 AI 사용 기록

| 출처                | 질문·참고 내용                                                                   | 내가 먼저 시도한 것                                                                               | 직접 검증한 방법(테스트)                                                                                        |
| ----------------- | -------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| AI (Day 1, 11-27) | `src` import 경로, 배열에 if를 못 쓰는 이유, `( )`와 `[ ]` 차이, Softmax backward 고급 인덱싱 | `if (x <= 0)`, `np.exp[...]`, `dx -= 1` 전체 적용                                             | `pytest` 재실행 후 커밋 `5a4328e` (18/36)                                                                   |
| AI (Day 2, 11-28) | ReLU backward, Affine backward의 shape 규칙, `.T` 뜻                           | Affine에서 `(self.x, dout)` 튜플                                                              | ReLU backward 통과 후 커밋 `8aa2d2d` (20/36)                                                               |
| AI (Day 3, 11-29) | `np.shape`를 계산에 쓰면 안 되는 이유, `SGD.update` 제자리 갱신, `train()` 4단계 호출 순서       | `np.shape(self.x.T @ dout)`, `params[key] -= params[key] + ...`, `model.forward(y_batch)` | 커밋 `9cfba77` (26/36) → `1e5a313` (30/36) → `7a8b1f7` (train). 최종 `pytest tests/` 36 passed (11-30 실행) |

## 7. 회고

- 이제 코드와 shape으로 설명할 수 있는 개념:Affine backward:행렬곱 (a,b)@(b,c)에서 안쪽 숫자를 맞추는 규칙에서 .T를 어디에 붙일지 정할 수 있다

- 아직 설명하기 어려운 개념:dW = x.T @ dout이 왜 chain rule의 결과인 이유와
gradient check의 최대 오차가 딱 0.0으로 나온 이유등의 결과 관련으로는 완전히 이해하지 못했다.
(다음부터 분량을 조절해가며 중심적으로 봐야할 파트임을 깨달음)

- 다시 구현한다면 먼저 확인할 것:함수마다 "받은 것 / 돌려줄 것 / 저장할 것"을 먼저보고 적어둔다.
