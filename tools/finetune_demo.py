# -*- coding: utf-8 -*-
"""직접 만든 분류 미세 튜닝 함수 2개의 결과를 눈으로 확인하는 데모.   python tools/finetune_demo.py"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from bpe import BPETokenizer
from finetune import classify_review, last_token_logits, prepare_for_classification
from model import GPTModel

torch.manual_seed(0)

cfg = {
    "vocab_size": 300,
    "context_length": 32,
    "emb_dim": 32,
    "n_heads": 4,
    "n_layers": 2,
    "drop_rate": 0.0,
    "qkv_bias": False,
}

print("== TODO 1: prepare_for_classification ==")
model = prepare_for_classification(GPTModel(cfg), num_classes=2)
model.eval()
print(f"교체된 out_head: in_features={model.out_head.in_features}, out_features={model.out_head.out_features}")
trainable = sorted({
    n.split(".")[0] + ("." + n.split(".")[1] if n.startswith("trf_blocks") else "")
    for n, p in model.named_parameters() if p.requires_grad
})
frozen = sorted({
    n.split(".")[0] + ("." + n.split(".")[1] if n.startswith("trf_blocks") else "")
    for n, p in model.named_parameters() if not p.requires_grad
})
print(f"학습 가능 모듈: {trainable}")
print(f"동결된 모듈:    {frozen}")

print("\n== TODO 2: last_token_logits ==")
short = torch.tensor([[5, 6, 7, 0, 0]])
longer = torch.tensor([[5, 6, 7, 0, 0, 0, 0]])
all_pad = torch.tensor([[0, 0, 0, 0]])
with torch.no_grad():
    l_short = last_token_logits(model, short, pad_token_id=0)
    l_longer = last_token_logits(model, longer, pad_token_id=0)
    l_pad = last_token_logits(model, all_pad, pad_token_id=0)
print(f"short logits  = {l_short[0].tolist()}")
print(f"longer logits = {l_longer[0].tolist()}")
print(f"padding 길이가 달라도 결과 동일: {torch.allclose(l_short, l_longer, atol=1e-5)}")
print(f"전부 pad인 샘플 shape = {tuple(l_pad.shape)}, 값 = {l_pad[0].tolist()}")

tok = BPETokenizer(vocab_size=300).train("이 영화 정말 재미있다 추천한다")
label = classify_review("이 영화 정말 재미있다", model, tok, torch.device("cpu"), max_length=16, pad_token_id=tok.get_pad_id())
print(f"\nclassify_review 결과(랜덤 가중치): {label!r}")
