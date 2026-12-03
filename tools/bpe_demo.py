# -*- coding: utf-8 -*-
"""직접 만든 BPE 함수 3개의 결과를 눈으로 확인하는 데모.   python tools/bpe_demo.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from bpe import BPETokenizer, get_pair_counts, merge_pair

print("== TODO 1: get_pair_counts ==")
for ids in ([1, 2, 1, 2, 3], [5, 5, 5], []):
    print(f"{ids} -> {get_pair_counts(ids)}")

print("\n== TODO 2: merge_pair ==")
for ids, pair in (([1, 2, 1, 2, 3], (1, 2)), ([5, 5, 5], (5, 5)), ([1, 2, 3], (7, 8))):
    print(f"{ids}, {pair} -> {merge_pair(ids, pair, 99)}")

print("\n== TODO 3: train ==")
corpus = "abab abab 안녕 안녕"
tok = BPETokenizer(vocab_size=270).train(corpus)
print(f"corpus = {corpus!r}, 단어장 크기 = {len(tok)}")
for rank, pair in enumerate(tok.merges):
    new_id = 260 + rank
    print(f"merge {rank}: {pair} -> {new_id} = {tok.id_to_token[new_id]!r}")

ids = tok.encode(corpus)
print(f"\nencode: 바이트 {len(corpus.encode('utf-8'))}개 -> 토큰 {len(ids)}개 {ids}")
print(f"decode: {tok.decode(ids)!r}  (원문과 같음: {tok.decode(ids) == corpus})")
