# -*- coding: utf-8 -*-
"""직접 만든 Dataset 슬라이딩 윈도 결과를 눈으로 확인하는 데모.   python tools/dataset_demo.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from bpe import BPETokenizer
from dataset import GPTDatasetV1, create_dataloader_v1


class _IdTokenizer:
    def encode(self, ids):
        return list(ids)


print("== TODO: GPTDatasetV1 (슬라이딩 윈도) ==")
sample_ids = [10, 11, 12, 13, 14]
ds_small = GPTDatasetV1(sample_ids, _IdTokenizer(), max_length=3, stride=1)
print(f"token_ids = {sample_ids}, max_length = 3, stride = 1 -> 샘플 수 = {len(ds_small)}")
for i in range(len(ds_small)):
    x, y = ds_small[i]
    print(f"  샘플 {i}: input={x.tolist()}  target={y.tolist()}")

print("\n== create_dataloader_v1 배치 확인 ==")
corpus = "오늘 영화 정말 재미있었다. 배우 연기도 좋고 연출도 훌륭하다. " * 4
tok = BPETokenizer(vocab_size=280).train(corpus)
dl = create_dataloader_v1(corpus, tok, batch_size=2, max_length=8, stride=4, shuffle=False)
print(f"전체 토큰 수 = {len(tok.encode(corpus))}, 배치 수 = {len(dl)}")
for step, (xb, yb) in enumerate(dl):
    print(f"  batch {step}: input shape={tuple(xb.shape)}, target shape={tuple(yb.shape)}")
    if step == 0:
        print(f"    첫 샘플 input[:5]={xb[0, :5].tolist()}, target[:5]={yb[0, :5].tolist()}")
    if step >= 1:
        break
