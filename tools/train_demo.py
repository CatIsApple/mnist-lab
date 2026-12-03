# -*- coding: utf-8 -*-
"""직접 만든 calc_loss_batch 결과를 눈으로 확인하는 데모.   python tools/train_demo.py"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from bpe import BPETokenizer
from model import GPTModel
from train import calc_loss_batch, generate, text_to_token_ids, token_ids_to_text

torch.manual_seed(0)
device = torch.device("cpu")

print("== TODO: calc_loss_batch ==")
cfg = {
    "vocab_size": 50,
    "context_length": 16,
    "emb_dim": 32,
    "n_heads": 4,
    "n_layers": 2,
    "drop_rate": 0.0,
    "qkv_bias": False,
}
model = GPTModel(cfg).to(device)
x = torch.randint(0, cfg["vocab_size"], (2, 8))
y = torch.randint(0, cfg["vocab_size"], (2, 8))

model.eval()
with torch.no_grad():
    init_loss = calc_loss_batch(x, y, model, device)
print(f"학습 전 loss = {init_loss.item():.4f}  (기대값 ln({cfg['vocab_size']}) = {math.log(cfg['vocab_size']):.4f})")

print("\n== 작은 배치 overfit 확인 (50 step) ==")
model.train()
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
for step in range(51):
    opt.zero_grad()
    loss = calc_loss_batch(x, y, model, device)
    loss.backward()
    opt.step()
    if step in (0, 25, 50):
        print(f"  step {step:2d}: loss = {loss.item():.4f}")

print("\n== 제공된 generate 확인 ==")
tok = BPETokenizer(vocab_size=280).train("안녕 안녕 반갑습니다 안녕하세요")
m_text = GPTModel({**cfg, "vocab_size": len(tok)}).to(device)
m_text.eval()
prompt_ids = text_to_token_ids("안녕", tok).to(device)
out_ids = generate(m_text, prompt_ids, max_new_tokens=6, context_size=cfg["context_length"], temperature=0.0)
print(f"입력 토큰 수 = {prompt_ids.shape[1]} -> 생성 후 = {out_ids.shape[1]}")
print(f"생성 문자열(랜덤 가중치): {token_ids_to_text(out_ids, tok)!r}")
