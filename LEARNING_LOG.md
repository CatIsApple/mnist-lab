# 학습 로그

매일 종료 전에 짧게 기록합니다. 동료 코드나 AI의 구현 제안을 보기 전에는 내가 시도한 내용을 먼저 남기세요.

## Day N - YYYY-MM-DD

### 오늘 직접 구현한 것

-

### 오늘 확인한 shape와 수식

- 입력/출력 shape:
- 손으로 확인한 계산:
- 반드시 성립해야 하는 조건:

### 막힌 지점과 해결 과정

- 증상:
- 내가 세운 가설:
- 시도 1:
- 시도 2:
- 해결 또는 다음 확인 항목:

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
|  |  |  |

### 코드 없이 답할 질문 3개

1.
2.
3.

## Day 2 - 2026-11-27 · SoftmaxWithLoss.backward

### 오늘 직접 구현한 것

- `SoftmaxWithLoss.backward` 시도 (`src/losses.py:83-90`), 테스트 미통과

### 오늘 확인한 shape와 수식

- 입력/출력 shape: `self.y_prob` (N, 10) → `dx` (N, 10)
- 손으로 확인한 계산: `dx = (y_prob - t_onehot) / N`
- 반드시 성립해야 하는 조건: 각 행의 합은 0이다 (확률의 합 1 - 정답 칸 1), 따라서 전체 합도 0이다

### 막힌 지점과 해결 과정

- 증상: `pytest` 결과 20 failed, 16 passed, 7 warnings (총 36개). `losses.py:89`에서 `divide by zero` 경고, `test_backward_value`와 `test_backward_sums_to_zero` 실패
- 원인 1: `-= 1`(또는 `- 1`)을 배열 전체에 적용해서 10개 칸 모두에서 1이 빠졌다. 행의 합이 0이 아니라 -9가 된다. `+=`로 바꾸면 방향까지 반대가 된다
- 원인 2: `/ shifted`로 나눴다. `shifted = x - max`이므로 최댓값 자리는 0이고, 0으로 나누게 된다. 공식에는 이 나눗셈이 없다
- 원인 3: `self.y_prob`는 이미 softmax를 거친 값인데 backward에서 softmax를 한 번 더 적용했다
- 해결 방향: 정답 칸에서만 1을 뺀다. 인덱스 배열을 쓰는 고급 인덱싱(fancy indexing) `dx[np.arange(N), 정답레이블] -= 1`을 쓴다
  1) `dx = self.y_prob.copy()`
  2) `dx[np.arange(N), self.y_true] -= 1`
  3) `return dx / N`
- 중간 관측: 한 번 고친 뒤 21 failed, 15 passed가 되었다. `N = (y_prob * exp) + shifted`로 만든 N이 배치 크기가 아니라 배열이어서 `test_backward_divides_by_batch_size`가 새로 실패했다 (실제 -2.0, 기대 -0.5)
- 해결: 정답 레이블 속성 이름은 `self.y_true`로 확인했다 (`losses.py:59`). 수정 후 Softmax backward 5개가 모두 통과하고 divide by zero 경고도 사라졌다 (18 failed, 18 passed)

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| AI (Claude) | `+=`, `-=`가 모든 칸에 적용되는 원인과 고급 인덱싱 방식 | `pytest` 재실행 결과 Softmax backward 5/5 통과 (2026-11-27) |

### 코드 없이 답할 질문 3개

1. `dx -= 1`과 `dx[np.arange(N), t] -= 1`은 각각 몇 개의 칸을 바꾸는가?
2. dx의 각 행의 합이 0이 되는 이유는 무엇인가?
3. backward에서 `.copy()`를 하지 않으면 어떤 테스트가 실패하고, 왜 실패하는가?

### 전체 테스트 현황 (2026-11-27 측정: 36개 중 18 통과, 18 실패)

| 완료 | 테스트 파일 · 클래스 | 개수 | 관련 범위 (구현할 곳) | 결과 |
| --- | --- | --- | --- | --- |
| [x] | `test_affine.py` · `TestAffineForward` | 4 | `src/layers.py:40` `Affine.forward` | 4/4 |
| [ ] | `test_affine.py` · `TestAffineBackward` | 4 | `src/layers.py:61` `Affine.backward` | 0/4 (`ValueError`) |
| [x] | `test_relu.py` · `TestReLUForward` | 3 | `src/activations.py:26` `ReLU.forward` | 3/3 |
| [ ] | `test_relu.py` · `TestReLUBackward` | 2 | `src/activations.py:44` `ReLU.backward` | 0/2 (`NotImplementedError`) |
| [x] | `test_softmax_with_loss.py` · `TestSoftmaxWithLossForward` | 6 | `src/losses.py:29` `SoftmaxWithLoss.forward` | 6/6 |
| [x] | `test_softmax_with_loss.py` · `TestSoftmaxWithLossBackward` | 5 | `src/losses.py:67` `SoftmaxWithLoss.backward` | 5/5 |
| [ ] | `test_sgd.py` · `TestSGD` | 4 | `src/optimizers.py:29` `SGD.update` | 0/4 (`NotImplementedError`) |
| [ ] | `test_gradient_check.py` · `TestGradientCheck` | 2 | `src/training.py:94` `gradient_check`. 이 함수가 Affine, ReLU, Softmax의 backward를 호출한다 | 0/2 |
| [ ] | `test_training_smoke.py` · `TestTrainingSmoke` | 6 | `src/training.py:39` `train`. 모든 레이어의 backward와 `SGD.update`를 사용한다 | 0/6 |

- gradient_check와 smoke 테스트는 여러 레이어를 함께 쓴다. 그래서 위의 backward와 SGD를 먼저 고쳐야 통과한다. 다른 원인이 따로 있는지는 미확인이다.
- 다음 순서: `ReLU.backward` → `Affine.backward` → `SGD.update` → gradient_check와 smoke 재실행
