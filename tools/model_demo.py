# -*- coding: utf-8 -*-
"""직접 만든 GPT 모델 구성 요소 5개의 결과를 눈으로 확인하는 데모.   python tools/model_demo.py"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from configs import SMOKE_CONFIG
from model import FeedForward, GPTModel, LayerNorm, TransformerBlock, generate_text_simple

torch.manual_seed(0)

print("== TODO 1: LayerNorm.forward ==")
ln = LayerNorm(8)
x_ln = torch.randn(2, 3, 8) * 5.0 + 3.0
y_ln = ln(x_ln)
print(f"입력 평균={x_ln.mean(-1)[0, 0]:.3f}, 표준편차={x_ln.std(-1, unbiased=False)[0, 0]:.3f}")
print(f"출력 평균={y_ln.mean(-1)[0, 0]:.6f}, 표준편차={y_ln.std(-1, unbiased=False)[0, 0]:.6f}")

print("\n== TODO 2: FeedForward.__init__ ==")
ff = FeedForward(SMOKE_CONFIG)
x_ff = torch.randn(2, 5, SMOKE_CONFIG["emb_dim"])
y_ff = ff(x_ff)
print(f"layers = {[type(l).__name__ for l in ff.layers]}")
print(f"입력 shape = {tuple(x_ff.shape)} -> 출력 shape = {tuple(y_ff.shape)}")

print("\n== TODO 3: TransformerBlock.forward ==")
blk = TransformerBlock(SMOKE_CONFIG)
blk.eval()
x_blk = torch.randn(2, 5, SMOKE_CONFIG["emb_dim"])
y_blk = blk(x_blk)
print(f"입력 shape = {tuple(x_blk.shape)} -> 출력 shape = {tuple(y_blk.shape)}")
print(f"출력 != 입력: {not torch.allclose(x_blk, y_blk)}")

print("\n== TODO 4: GPTModel.forward ==")
model = GPTModel(SMOKE_CONFIG)
model.eval()
idx = torch.randint(0, SMOKE_CONFIG["vocab_size"], (2, 6))
logits = model(idx)
print(f"in_idx shape = {tuple(idx.shape)} -> logits shape = {tuple(logits.shape)}")
same_tok_logits = model(torch.tensor([[7, 7]]))
print(f"같은 토큰 [7, 7]의 위치 0과 1 출력이 다름(pos_emb 적용): {not torch.allclose(same_tok_logits[0, 0], same_tok_logits[0, 1])}")

print("\n== TODO 5: generate_text_simple ==")
prompt = torch.randint(0, SMOKE_CONFIG["vocab_size"], (1, 4))
generated = generate_text_simple(model, prompt, max_new_tokens=5, context_size=SMOKE_CONFIG["context_length"])
print(f"prompt = {prompt[0].tolist()} -> generated = {generated[0].tolist()} (길이 {prompt.shape[1]} -> {generated.shape[1]})")

long_prompt = torch.randint(0, SMOKE_CONFIG["vocab_size"], (1, SMOKE_CONFIG["context_length"] + 6))
long_gen = generate_text_simple(model, long_prompt, max_new_tokens=3, context_size=SMOKE_CONFIG["context_length"])
print(f"context_length 초과 입력 ({long_prompt.shape[1]}) -> 생성 후 ({long_gen.shape[1]})")
