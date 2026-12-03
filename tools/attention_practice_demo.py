# -*- coding: utf-8 -*-
"""직접 만든 scaled_dot_product_attention 결과를 눈으로 확인하는 데모.   python tools/attention_practice_demo.py"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from attention_practice import scaled_dot_product_attention

torch.manual_seed(0)

print("== TODO: scaled_dot_product_attention (작은 예제, mask 없음) ==")
x = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])
out, w = scaled_dot_product_attention(x, x, x)
print(f"입력 shape = {tuple(x.shape)} -> context shape = {tuple(out.shape)}, weights shape = {tuple(w.shape)}")
print("attn_weights[0]:")
print(w[0].round(decimals=4))
print(f"행 합 = {w[0].sum(dim=-1).tolist()}")

print("\n== causal mask 적용 (미래 가리기) ==")
T = 4
q = torch.randn(1, T, 4)
k = torch.randn(1, T, 4)
v = torch.randn(1, T, 4)
mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
out_c, w_c = scaled_dot_product_attention(q, k, v, mask=mask)
print("causal attn_weights[0]:")
print(w_c[0].round(decimals=4))
print(f"상삼각(미래) 가중치 합 = {w_c[0][mask].sum().item():.6f}")

v_changed = v.clone()
v_changed[0, 3] = torch.randn(4)
out_c2, _ = scaled_dot_product_attention(q, k, v_changed, mask=mask)
print(f"마지막 토큰 변경 후 앞 3개 출력 불변: {torch.allclose(out_c[0, :3], out_c2[0, :3], atol=1e-5)}")

print("\n== 4차원 입력 (B, H, T, D) 및 dropout 확인 ==")
q4, k4, v4 = torch.randn(2, 3, 4, 4), torch.randn(2, 3, 4, 4), torch.randn(2, 3, 4, 4)
drop = torch.nn.Dropout(p=0.5)
drop.train()
out4, w4 = scaled_dot_product_attention(q4, k4, v4, mask=mask, dropout=drop)
print(f"4D context shape = {tuple(out4.shape)}, weights shape = {tuple(w4.shape)}")
print(f"반환된 weight 행 합(dropout 전) = {w4.sum(dim=-1)[0, 0].round(decimals=4).tolist()}")
