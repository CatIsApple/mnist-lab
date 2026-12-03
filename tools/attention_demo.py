# -*- coding: utf-8 -*-
"""직접 만든 MultiHeadAttention 결과를 눈으로 확인하는 데모.   python tools/attention_demo.py"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from attention import MultiHeadAttention

torch.manual_seed(0)

print("== TODO: MultiHeadAttention.forward ==")
mha = MultiHeadAttention(d_in=6, d_out=8, context_length=16, dropout=0.0, num_heads=2)
mha.eval()
x = torch.randn(2, 4, 6)
out, w = mha(x, causal_mask=True, return_attention_weights=True)
print(f"입력 shape = {tuple(x.shape)} -> 출력 shape = {tuple(out.shape)}, weights shape = {tuple(w.shape)}")
print("head 0 causal weights (batch 0):")
print(w[0, 0].detach().round(decimals=4))
print(f"행 합 = {w[0, 0].sum(dim=-1).detach().tolist()}")

print("\n== causal_mask=False 및 미래 토큰 불변성 확인 ==")
_, w_nocausal = mha(x, causal_mask=False, return_attention_weights=True)
print(f"causal_mask=False 일 때 (0, 3) 가중치 = {w_nocausal[0, 0, 0, 3].item():.4f}")

x_future = x.clone()
x_future[0, 3] = torch.randn(6)
out_future = mha(x_future, causal_mask=True)
print(f"미래 토큰(index 3) 변경 시 과거 출력(0..2) 불변: {torch.allclose(out[0, :3], out_future[0, :3], atol=1e-5)}")
