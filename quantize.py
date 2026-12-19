"""INT8 для Pico: веса матриц в int8 с отдельным масштабом на каждую строку.

Почему построчно: у разных выходов разный размах весов, один масштаб на всю матрицу съел бы точность.
LayerNorm (2·d чисел на слой) оставляем float32: это сотни байт, а на Pico их переведём в фиксированную точку.

Проверка потерь: «фальшивая» квантизация в PyTorch. Веса округляем до int8, входы каждого
умножения на матрицу тоже округляем до int8 (динамический масштаб на вектор, как будет на чипе).

Запуск: python quantize.py small_long_kd_large  -> model_<имя>_int8.bin + сравнение с float
"""
import json, sys
import torch
import torch.nn as nn
from train import CharGPT, STOI
from export import tensors
import evaluate

def quant_rows(w):
    """float [rows, cols] -> (int8 [rows, cols], масштаб [rows])."""
    scale = w.abs().amax(dim=1).clamp(min=1e-8) / 127
    q = torch.round(w / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return q, scale


def quant_act(x):
    """Вход умножения: int8 с одним масштабом на вектор (по последней оси)."""
    s = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127
    return torch.round(x / s).clamp(-127, 127) * s


class QLinear(nn.Module):
    def __init__(self, lin):
        super().__init__()
        q, s = quant_rows(lin.weight.data)
        self.weight = nn.Parameter(q.float() * s[:, None], requires_grad=False)

    def forward(self, x):
        return quant_act(x) @ self.weight.T


def fake_quant(model):
    for b in model.blocks:
        b.qkv, b.proj = QLinear(b.qkv), QLinear(b.proj)
        b.mlp[0], b.mlp[2] = QLinear(b.mlp[0]), QLinear(b.mlp[2])
    for emb in (model.tok, model.pos):
        q, s = quant_rows(emb.weight.data)
        emb.weight.data = q.float() * s[:, None]

    def forward(idx):
        # выходной слой = тот же эмбеддинг, его вход тоже квантуем
        x = model.tok(idx) + model.pos(torch.arange(idx.shape[1], device=idx.device))
        for blk in model.blocks:
            x = blk(x)
        return quant_act(model.ln(x)) @ model.tok.weight.T
    model.forward = forward
    return model


def export_int8(name, ck):
    d, L, H, ctx = ck["cfg"]
    sd = ck["model"]
    model = CharGPT(d, L, H, ctx).eval()
    model.load_state_dict(sd)
    model = fake_quant(model)
    ids = [0] + [STOI[c] for c in "привет, как дела"]
    with torch.no_grad():
        logits = model(torch.tensor([ids]))[0, -1].tolist()
    head = {"d": d, "layers": L, "heads": H, "ctx": ctx, "vocab": ck["vocab"], "dtype": "int8",
            "check": {"ids": ids, "logits": logits}}
    size = 0
    with open(f"model_{name}_int8.bin", "wb") as f:
        f.write(json.dumps(head, ensure_ascii=False).encode() + b"\n")
        for t in tensors(sd, L):   # порядок как в export.py
            t = t.float()
            if t.dim() == 2:   # матрица: int8 + масштабы строк
                q, s = quant_rows(t)
                f.write(q.numpy().tobytes()); f.write(s.numpy().astype("<f4").tobytes())
                size += q.numel() + 4 * s.numel()
            else:              # LayerNorm: float32
                f.write(t.numpy().astype("<f4").tobytes())
                size += 4 * t.numel()
    print(f"model_{name}_int8.bin: {size/1024:.0f} КБ весов")


def main(name):
    ck = torch.load(f"ckpt_{name}.pt", map_location="cuda")
    sets = {"чаты": evaluate.val_lines("ru_chat"), "пикабу": evaluate.val_lines("ru_pikabu")}
    for label, quant in (("float32", False), ("int8", True)):
        model = CharGPT(*ck["cfg"]).cuda().eval()
        model.load_state_dict(ck["model"])
        if quant:
            model = fake_quant(model)
        res = " | ".join(f"{k}: экономия {s:.1%}, верных {a:.0%}" for k, (s, a) in
                         ((k, evaluate.simulate(model, v)) for k, v in sets.items()))
        print(f"{name} {label}: {res}", flush=True)
    export_int8(name, {**ck, "model": {k: v.cpu() for k, v in ck["model"].items()}})


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "small")
