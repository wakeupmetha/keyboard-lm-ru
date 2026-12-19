"""Выгружает модель в простой бинарный формат для Rust (а потом и для C на Pico).

Формат: первая строка JSON {d, layers, heads, ctx, vocab, check}, дальше float32 little-endian
в порядке ORDER. check: пример входа и ожидаемых логитов, им Rust проверяет, что считает так же.

Запуск: python export.py base   -> model_base.bin
"""
import json, sys
import numpy as np
import torch
from train import CharGPT, STOI


def tensors(sd, layers):
    yield sd["tok.weight"]
    yield sd["pos.weight"]
    for i in range(layers):
        p = f"blocks.{i}."
        for k in ["ln1.weight", "ln1.bias", "qkv.weight", "proj.weight", "ln2.weight", "ln2.bias",
                  "mlp.0.weight", "mlp.2.weight"]:
            yield sd[p + k]
    yield sd["ln.weight"]
    yield sd["ln.bias"]


def main(name):
    ck = torch.load(f"ckpt_{name}.pt", map_location="cpu")
    d, L, H, ctx = ck["cfg"]
    model = CharGPT(d, L, H, ctx).eval()
    model.load_state_dict(ck["model"])
    sample = "привет, как дела"
    ids = [0] + [STOI[c] for c in sample]
    with torch.no_grad():
        logits = model(torch.tensor([ids]))[0, -1].tolist()
    head = {"d": d, "layers": L, "heads": H, "ctx": ctx, "vocab": ck["vocab"],
            "check": {"ids": ids, "logits": logits}}
    with open(f"model_{name}.bin", "wb") as f:
        f.write(json.dumps(head, ensure_ascii=False).encode() + b"\n")
        for t in tensors(ck["model"], L):
            f.write(t.float().numpy().astype("<f4").tobytes())
    n = sum(t.numel() for t in tensors(ck["model"], L))
    print(f"model_{name}.bin: {n} весов")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "base")
