"""
Causal Multi-Head Self-Attention.  (교재 3.6.2)  ★ 이 과정의 핵심입니다.

[학생 구현] forward  (약 8줄)
[제공]     __init__ (W_query, W_key, W_value, out_proj, dropout, causal mask buffer)

score, mask, softmax 계산은 Day 4에 만든 scaled_dot_product_attention을 그대로 사용합니다.
여기서 새로 익힐 개념은 "d_out개의 feature를 num_heads개 head로 나누어 동시에 계산하고 다시 합치는 것"입니다.
"""
import torch
import torch.nn as nn

try:
    from .attention_practice import scaled_dot_product_attention
except ImportError:
    from attention_practice import scaled_dot_product_attention


class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out은 num_heads로 나누어떨어져야 합니다"
        # ---------------- 아래는 전부 제공됩니다 ----------------
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        # 미래 위치(대각선 위쪽)가 1인 상삼각 행렬. 대각선(자기 자신)은 가리지 않습니다.
        self.register_buffer(
            "mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))

    def forward(self, x, causal_mask=True, return_attention_weights=False):
        """
        TODO (약 8줄): head를 나누고, Day 4 함수로 attention을 계산한 뒤, head를 다시 합칩니다.

            B, T, d_in = x.shape
            H, D = self.num_heads, self.head_dim          # self.d_out == H * D

            단계                                            기대 shape
            1) W_query, W_key, W_value                     queries, keys, values 각각 (B, T, d_out)
            2) head 분리: 각 token의 d_out개 feature를        (B, H, T, D)
               H개 구간(각 D개)으로 나누고 head 축을 앞으로
            3) causal_mask가 True이면 self.mask를 bool로 바꿔 [:T, :T]만 사용
            4) scaled_dot_product_attention 호출            context_vec (B, H, T, D), attn_weights (B, H, T, T)
               self.dropout을 함께 넘깁니다
            5) head 결합: 2)의 역순                          (B, T, d_out)
            6) out_proj                                     (B, T, d_out)

        반환:
            return_attention_weights=False -> context_vec
            return_attention_weights=True  -> (context_vec, attn_weights)

        막히면 각 단계 뒤에서 print(t.shape)로 위 표와 대조하세요.

        자주 하는 실수:
        - (B, T, d_out)을 곧바로 (B, H, T, D)로 view  -> shape는 맞지만 token과 head가 섞임
                                                        (head 분리 테스트 실패)
        - mask를 [:T, :T]로 자르지 않음               -> shape 불일치
        - 결합할 때 축을 바꾼 뒤 바로 view              -> RuntimeError (memory layout 문제)
        - self.dropout을 넘기지 않음                   -> attention dropout 테스트 실패
        """
        B, T, d_in = x.shape
        H, D = self.num_heads, self.head_dim

        # ── 보기 (4·5단계 빈칸용. 섞여 있음. 빈칸 ____ 하나에 단어 하나. 7개 중 2개만 쓴다) ──
        #   causal_mask    softmax    mask    register_buffer
        #   dropout        scaled_dot_product_attention    attn_weights
        # 남은 빈칸: 4·5단계에 1개씩, 모두 2개. 각 단계 아래 "[지난 답]" 주석에 무엇을 헷갈렸는지 적어 두었다.
        # (3·6·8단계는 고쳐서 맞다. 그 아래 [지난 답]은 기록으로 남겨 두었다)
        # 막히면 각 단계 뒤에 print(queries.shape)처럼 찍어서 docstring 표의 기대 shape와 대조한다.

        # 1. Q, K, V 투영: (B, T, d_in) -> 각각 (B, T, d_out)
        #    (지운 것: nn.Linear(...)로 한 번 더 감싼 부분.
        #     self.W_query는 __init__에서 이미 만든 Linear 층이라 x를 넣어 호출만 하면 된다.
        #     nn.Linear(텐서)는 "새 층을 만들어라"라는 뜻이 되어 TypeError가 난다)
        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        # 2. head 축 분리: 마지막 차원 d_out을 (H, D) 두 차원으로 나눈다
        #    (B, T, d_out) -> (B, T, H, D).  d_out == H * D라서 원소 수는 그대로다
        #    (지운 것: .torch — 텐서에는 torch라는 속성이 없어 AttributeError.
        #     reshape(self.d_out) — 숫자 하나만 주면 "원소 d_out개짜리 1차원"을 요구해 원소 수가 안 맞는다)
        #    질문: 앞의 두 축(B, T)은 그대로 두고, 마지막 축만 둘로 쪼개려면 네 칸에 무엇을 적어야 하나?
        queries = queries.reshape(B, T, H, D)
        keys = keys.reshape(B, T, H, D)
        values = values.reshape(B, T, H, D)

        # 3. head 축을 앞으로 이동: (B, T, H, D) -> (B, H, T, D)
        #    왜: Day 4 함수는 마지막 두 축(T, D)만 쓴다. head 축이 T 앞에 있어야 head마다 따로 (T, T) 점수가 나온다
        #    torch.transpose(텐서, a, b)는 a번 축과 b번 축을 맞바꾼다.
        #    질문: (B, T, H, D)에서 축 번호를 0부터 세면 T와 H는 각각 몇 번인가?
        queries = torch.transpose(queries, 1, 2)
        keys = torch.transpose(keys, 1, 2)
        values = torch.transpose(values, 1, 2)
        # [지난 답] torch.reshape(queries, T, H) → TypeError: reshape()는 인자를 2개만 받는다
        # 추정한 이유: 2단계에서 reshape를 썼고, 화살표 (B, T, H, D) -> (B, H, T, D)에 T와 H가 보여서
        #   "모양을 또 바꾸니 reshape, 자리가 바뀌는 건 T와 H"로 읽었을 가능성이 있다.
        # 헷갈린 것 ① reshape와 transpose는 다른 일이다.
        #   reshape: 원소를 앞에서부터 순서대로 읽어 새 모양에 다시 채운다. 원소의 줄 순서는 그대로다.
        #   transpose: 축 두 개의 자리를 맞바꾼다. 같은 토큰·같은 head의 값이 통째로 새 자리로 따라간다.
        #   여기서 원하는 것은 뒤쪽이다. 앞쪽으로 하면 shape만 맞고 토큰과 head가 섞인다 (docstring "자주 하는 실수" 첫 줄).
        # 헷갈린 것 ② 축 '크기'와 축 '번호'.
        #   T, H는 그 축의 크기(예: T=4, H=2)다. transpose의 두 숫자는 "몇 번째 축인가"이고, 맨 앞 B가 0번이다.
        #   6단계에도 같은 헷갈림이 있다.

        # 4. Mask 처리
        #    causal_mask는 인자로 받은 True/False 값(파이썬 bool)일 뿐이다.
        #    가릴 위치를 담은 텐서는 __init__에서 register_buffer로 저장해 둔 쪽이다 (값은 0/1 실수).
        #    그래서 그 텐서를 꺼내 bool로 바꾼 뒤, 지금 길이 T에 맞게 앞 T×T만 잘라 쓴다.
        #    (지운 것: causal_mask.__bool__() — True/False를 돌려줄 뿐이라 [:T, :T]로 자를 수 없다)
        if causal_mask == True:
            mask = self.mask.bool()[:T, :T]
        else:
            mask = None
        # [지난 답] self.register_buffer.bool.softmax() → AttributeError: 메서드에는 bool이라는 속성이 없다
        # 추정한 이유: 위 주석의 "register_buffer로 저장해 둔 쪽"을 읽고, 저장한 함수 이름을 그대로 적었을 가능성이 있다.
        #   softmax는 "어텐션에는 softmax가 있다"는 기억에서 붙였을 가능성이 있다.
        # 헷갈린 것 ① register_buffer는 "저장하는 동작"이고, 저장된 텐서 자체가 아니다.
        #   __init__의 register_buffer("이름", 텐서)는 그 텐서를 self.이름 으로 꺼내 쓸 수 있게 등록한다.
        #   질문: __init__에서 첫 번째 인자로 준 문자열은 무엇인가?
        # 헷갈린 것 ② mask는 "가릴 칸이 어디인가"를 True/False로 적은 표일 뿐이다.
        #   softmax는 그 표로 점수를 가린 뒤에 Day 4 함수 안에서 한다. 여기서 mask에 softmax를 하지 않는다.
        # (bool은 맞게 골랐다. 메서드라 끝에 ()가 붙어야 실행된다)
        # [지난 답 2] self.head_dim → AttributeError: 'int' object has no attribute 'bool'
        # [지난 답 3] self.causal_mask → AttributeError: 'MultiHeadAttention' object has no attribute 'causal_mask'
        # 추정한 이유: 세 번 모두 "self. 뒤에 무언가 그럴듯한 이름"을 넣어 보는 식이었다.
        #   그리고 왼쪽 변수 이름이 이미 mask라서, 오른쪽에 같은 이름을 쓰면 안 된다고 여겼을 가능성이 있다.
        # 헷갈린 것 ① self.로 꺼낼 수 있는 이름은 정해져 있다.
        #   __init__에서 "self.이름 = ..."으로 만든 것, 또는 register_buffer("이름", ...)로 등록한 것뿐이다.
        #   head_dim은 그중 하나지만 정수(D)다. causal_mask는 그 목록에 없다 (forward의 인자라서 self 없이 쓴다).
        #   질문: __init__을 위에서 아래로 훑었을 때, 0/1 표(텐서)를 담은 이름은 무엇인가?
        # 헷갈린 것 ② 왼쪽의 mask와 self.(무엇)은 서로 다른 물건이다.
        #   왼쪽 mask: 이 forward 안에서만 쓰는 지역 변수. bool이고 크기는 T×T.
        #   self.(무엇): 객체에 붙어 있는 텐서. 0/1 실수이고 크기는 context_length×context_length.
        #   그래서 두 쪽 이름이 같아도 문제없다. 오른쪽 것을 bool로 바꾸고 잘라서 왼쪽에 담는 것이다.

        # 5. Attention 계산: 맨 위에서 import한 Day 4 함수를 그대로 부른다
        #    그 함수의 인자 순서: (queries, keys, values, mask=None, dropout=None)
        #    dropout 자리에는 확률 숫자가 아니라 __init__에서 만든 nn.Dropout 층을 넘긴다 (마지막 칸은 두 단어).
        #    반환: context_vec (B, H, T, D), attn_weights (B, H, T, T)
        #    (지운 힌트: "self.attention은 nn.MultiheadAttention" — 이 클래스에는 self.attention이 없고, docstring 4단계와 다르다)
        context_vec, attn_weights = scaled_dot_product_attention(
            queries,
            keys,
            values,
            mask,
            self.dropout,
        )
        # [지난 답] causal_mask(...) → TypeError: 'bool' object is not callable
        # 추정한 이유: 이름에 mask가 들어 있어서 "causal attention을 해 주는 함수"로 읽었을 가능성이 있다.
        # 헷갈린 것: causal_mask는 forward(self, x, causal_mask=True, ...)로 받은 True/False 값이다. 함수가 아니다.
        #   부를 함수는 이 파일 맨 위 import 줄에 이름이 있다.
        # (괄호 안 다섯 칸은 순서까지 맞게 채웠다)
        # [지난 답 2] self.dropout(...) → TypeError: Dropout.forward() takes 2 positional arguments but 6 were given
        #   (2 = self + 텐서 1개. 넘긴 것은 self + 5개 = 6개)
        # 추정한 이유: 4단계처럼 "self. 뒤에서 함수처럼 보이는 것"을 찾았고, 마지막 칸에 dropout이 있어서 그 이름을 골랐을 가능성이 있다.
        # 헷갈린 것: 부품과 함수의 차이.
        #   self.dropout은 이 객체가 가진 부품(nn.Dropout 층)이다. 텐서 하나를 받아 일부 값을 0으로 만드는 일만 한다.
        #   어텐션 계산을 하는 함수는 이 객체의 부품이 아니라, 파일 맨 위 import로 가져온 함수다.
        #   import로 가져온 함수는 self. 없이 이름만으로 부른다.
        #   질문: 13~16번째 줄 근처 import 문에서 가져온 이름은 무엇인가?

        # 6. Head 결합 ①: 3단계의 역순으로 축을 되돌린다. (B, H, T, D) -> (B, T, H, D)
        #    (지운 힌트: "결과는 보통 (B, T, d_out)이라 transpose가 필요 없을 수 있다" —
        #     Day 4 함수에 (B, H, T, D)를 넣으면 (B, H, T, D)로 나온다. print(context_vec.shape)로 직접 확인)
        context_vec = torch.transpose(context_vec, 1, 2)
        # [지난 답] torch.transpose(context_vec, H, T)
        #   → H=2, T=4면 IndexError (축은 0~3번뿐인데 4번을 달라고 함)
        #   → H=2, T=3이면 에러 없이 2번 축과 3번 축(T와 D)이 바뀐다. 에러가 안 나도 틀린 결과다.
        # 추정한 이유: 3단계와 같다. 화살표 (B, H, T, D) -> (B, T, H, D)에서 자리가 바뀌는 글자 H, T를 그대로 적었을 가능성이 있다.
        # 헷갈린 것: 3단계 ②와 같은 "축 크기 vs 축 번호". transpose를 고른 것은 맞다.
        #   질문: (B, H, T, D)에서 H와 T는 0부터 세어 몇 번 축인가? 3단계의 답과 비교하면 어떤가?

        # 7. Head 결합 ②: transpose는 데이터를 옮기지 않고 읽는 순서만 바꾼다.
        #    그래서 이 상태로 바로 view하면 RuntimeError가 난다. 메모리를 새 순서대로 다시 깔아 주는 메서드를 부른다
        context_vec = context_vec.contiguous()
        # [지난 답] contiguous(d_in) → TypeError: contiguous() takes 0 positional arguments but 1 was given
        #   (지운 것: 괄호 안의 d_in. contiguous는 메서드 이름만 맞으면 되고, 받는 크기 인자가 없다)
        # 추정한 이유: 8단계 주석에서 d_in 이야기를 읽고, 크기를 어딘가에 넘겨야 한다고 여겼을 가능성이 있다.
        # 헷갈린 것: contiguous는 shape를 바꾸지 않는다. 값의 순서대로 메모리를 다시 깔기만 해서 크기 정보가 필요 없다.
        #   확인: contiguous 앞뒤로 print(context_vec.shape)를 찍으면 같은 값이 나온다.

        # 8. Head 결합 ③: 2단계의 역순. 마지막 두 축(H, D)을 하나로 합친다. (B, T, H, D) -> (B, T, d_out)
        #    -1은 "남은 원소 수로 알아서 채워라"라는 뜻이다
        context_vec = context_vec.view(B, T, -1)
        # [지난 답] view(B, T, d_in)
        #   → d_in=6, d_out=8이면 RuntimeError: shape '[2, 4, 6]' is invalid for input of size 64
        #   → d_in과 d_out이 같은 설정(GPT 모델 안에서는 둘 다 emb_dim)에서는 우연히 맞아서 에러가 안 난다.
        #     그래서 모델 테스트는 통과하고 attention 테스트(d_in ≠ d_out인 경우)에서만 깨질 수 있다.
        # 추정한 이유: 맨 위 B, T, d_in = x.shape에서 "x의 마지막 크기"를 꺼냈으니, 출력도 그 크기로 돌아간다고 생각했을 가능성이 있다.
        # 헷갈린 것: 출력의 마지막 크기는 입력 크기(d_in)가 아니라 H×D다. 1단계 W_query가 d_in을 이미 다른 크기로 바꿨다.
        #   질문: 1단계 주석의 "(B, T, d_in) -> (B, T, d_out)"에서 이후 단계들의 마지막 크기는 어느 쪽을 따르나?

        # 9. 출력 투영: __init__에서 만든 마지막 Linear 층에 통과시킨다. (B, T, d_out) -> (B, T, d_out)
        context_vec = self.out_proj(context_vec)

        # 10. 반환
        if return_attention_weights == False:
            return context_vec

        return context_vec, attn_weights