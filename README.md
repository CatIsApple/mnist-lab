# 6조 Mini GPT · 가장 높은 확률을 알면서 왜 굳이 추첨할까?

네이버 영화 리뷰로 학습한 Mini GPT에 같은 시작 구절을 주고, Greedy와 세 가지 샘플링 설정으로 생성한 이어쓰기를 비교했다. [전체 발표 README](gpt-lab-v2_JK/README.md) · [디코딩 실험 결과](gpt-lab-v2_JK/DECODING_RESULTS.md)

## 실험을 활용한다면

![왼쪽은 한 번 요청해 Greedy로 리뷰 한 편을 받는 예시. 오른쪽은 같은 구절에서 기본 Sampling으로 100회 생성해 서로 다른 초안을 얻은 예시.](gpt-lab-v2_JK/report-assets/review-generation-goals.svg)

## 나의 결론

![서로 다른 영화 감상에서 문맥별 다음 토큰의 확률을 배우고, 샘플링으로 다양한 이어쓰기를 생성하는 과정](gpt-lab-v2_JK/report-assets/from-reviews-to-language.svg)

같은 “이 영화는…”으로 시작해도 사람마다 다른 감상을 이어 간다. GPT는 사람들이 글을 이어 간 패턴을 배우고, 샘플링은 그 가능성이 여러 출력으로 드러나게 한다.
