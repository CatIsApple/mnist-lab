# 학습 로그

매일 종료 전에 짧게 기록합니다. 동료 코드나 AI의 구현 제안을 보기 전에는 내가 시도한 내용을 먼저 남기세요.

## AI 사용 기록 모음 (Day 1~3)

| Day | 날짜         | AI에게 물은 것                                                                                                                                 | 내가 먼저 시도한 것                                                                                                                 | 검증한 방법                                                                     |
| --- | ---------- | ----------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| 1   | 2026-11-27 | Softmax forward의 `TypeError: 'numpy.ufunc' object is not subscriptable` 원인, backward에서 정답 칸만 1을 빼는 고급 인덱싱                                 | `dx -= 1`을 배열 전체에 적용, `/ shifted`로 나눔                                                                                       | `pytest` 전체 36개 중 18개 통과, Softmax forward 6/6·backward 5/5                 |
| 2   | 2026-11-28 | ReLU backward 힌트, Affine backward의 shape 규칙과 `.T`(전치) 뜻, `np.shape`가 값이 아니라 크기만 준다는 점, NumPy 비균질 배열 오류와 `for`/`while` 문법, 배열 출력의 공백 정렬 규칙 | Affine에서 `(self.x, dout)` 튜플, `np.shape(...)`로 감싼 계산                                                                        | ReLU 2/2 통과, 전체 36개 중 20개 통과 (7차 실행)                                       |
| 3   | 2026-11-29 | `SGD.update`의 제자리 갱신(`-=`), `train()` TODO 1~4 호출 순서와 인자, REPORT 1번 backward shape와 `scalar` 확인 방법                                        | `params[key] = params[key] - ...`, `params[key] -= params[key] + ...`, `model.forward(y_batch)`로 손실 계산, `model.parmas(...)` | SGD 테스트와 `selfcheck.py --all` forward trace 확인. `pytest tests/ -v` 로 최종 확인 |
