"""Символьная модель для клавиатуры: маленький GPT, который учится предсказывать следующую букву.

Текст приводится к нижнему регистру: регистр знает прошивка (Shift), модели он не нужен,
а словарь становится вдвое меньше. Строки разделены '\n': это начало/конец реплики.

Запуск: python train.py small   (конфиги ниже, small рассчитан на RP2040)
"""
import math, re, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = "\n абвгдеёжзийклмнопрстуфхцчшщъыьэюяabcdefghijklmnopqrstuvwxyz0123456789.,!?-:;()\"'%"
STOI = {c: i for i, c in enumerate(VOCAB)}
TO_BYTE = {ord(c): chr(i) for i, c in enumerate(VOCAB)}   # символ -> номер в словаре, одним translate

CONFIGS = {
    # имя: (d_model, слои, головы, контекст, шаги)
    "tiny": (32, 4, 2, 64, 15000),    # ~55K параметров, как в статье
    "small": (64, 5, 4, 64, 25000),   # ~260K, целевая для RP2040
    "base": (128, 6, 4, 96, 30000),   # ~1.2M, для сравнения и для ПК
    "large": (256, 8, 8, 128, 40000), # ~6.3M, учитель для дистилляции
    "small_wide": (80, 4, 4, 64, 25000),  # тот же бюджет ~310K, шире и мельче
    "small_deep": (56, 7, 4, 64, 25000),  # тот же бюджет ~270K, уже и глубже
    "small_long": (64, 5, 4, 64, 60000),  # small, но дольше учим
    "tiny_long": (32, 4, 2, 64, 40000),   # ~55K, для самых слабых чипов
    "medium": (96, 6, 4, 96, 40000),      # ~700K, для RP2350
    "xl": (384, 8, 8, 128, 40000),        # ~14M, для ПК
}
SOURCES = {"ru_chat": 0.40, "ru_pikabu": 0.45, "ru_wiki": 0.15}


def normalize(line):
    line = re.sub(r"</?\w+", " ", line.lower())   # остатки html в пикабу
    line = line.replace("«", '"').replace("»", '"').replace("—", "-").replace("–", "-")
    line = "".join(c for c in line if c in STOI)
    return " ".join(line.split())


def encode_file(name):
    cache = Path(f"data/{name}.u8")
    if cache.exists():
        return np.fromfile(cache, dtype=np.uint8)
    out = bytearray()
    with open(f"data/{name}.txt", encoding="utf-8") as f:
        for line in f:
            line = normalize(line)
            if len(line) >= 8:
                out += line.translate(TO_BYTE).encode("latin-1") + b"\0"
    arr = np.frombuffer(bytes(out), dtype=np.uint8)
    arr.tofile(cache)
    return arr


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d, bias=False), nn.GELU(), nn.Linear(4 * d, d, bias=False))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, C))
        return x + self.mlp(self.ln2(x))


class CharGPT(nn.Module):
    def __init__(self, d, n_layer, n_head, ctx):
        super().__init__()
        self.ctx = ctx
        self.tok = nn.Embedding(len(VOCAB), d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, n_head) for _ in range(n_layer))
        self.ln = nn.LayerNorm(d)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.ln(x) @ self.tok.weight.T   # общие веса с эмбеддингом: экономия памяти на чипе


def batches(data, ctx, bs, device):
    names = list(SOURCES)
    probs = np.array([SOURCES[n] for n in names])
    while True:
        src = np.random.choice(len(names), bs, p=probs)
        rows = []
        for s in src:
            arr = data[names[s]]
            i = np.random.randint(0, len(arr) - ctx - 1)
            rows.append(arr[i:i + ctx + 1])
        t = torch.from_numpy(np.stack(rows).astype(np.int64)).to(device, non_blocking=True)
        yield t[:, :-1], t[:, 1:]


@torch.no_grad()
def evaluate(model, val, ctx, device, n=40):
    model.eval()
    res = {}
    for name, arr in val.items():
        g = torch.Generator().manual_seed(0)
        idx = torch.randint(0, len(arr) - ctx - 1, (n * 64,), generator=g).numpy()
        rows = np.stack([arr[i:i + ctx + 1] for i in idx]).astype(np.int64)
        t = torch.from_numpy(rows).to(device)
        loss = F.cross_entropy(model(t[:, :-1]).flatten(0, 1), t[:, 1:].flatten())
        res[name] = loss.item() / math.log(2)   # бит на символ
    model.train()
    return res


def main(cfg_name, teacher_name=None):
    """teacher_name: дистилляция, учимся повторять распределение крупной модели, а не только правильную букву."""
    d, L, H, ctx, steps = CONFIGS[cfg_name]
    out_name = cfg_name + (f"_kd_{teacher_name}" if teacher_name else "")
    device = "cuda"
    torch.manual_seed(0); np.random.seed(0)
    data, val = {}, {}
    for n in SOURCES:
        arr = encode_file(n)
        cut = int(len(arr) * 0.995)            # последние 0.5% каждого источника на проверку
        data[n], val[n] = arr[:cut], arr[cut:]
        print(f"{n}: {len(arr)/1e6:.0f}M символов", flush=True)

    model = CharGPT(d, L, H, ctx).to(device)
    print(f"{out_name}: {sum(p.numel() for p in model.parameters())/1e3:.0f}K параметров", flush=True)
    teacher = None
    if teacher_name:
        ck = torch.load(f"ckpt_{teacher_name}.pt", map_location=device)
        teacher = CharGPT(*ck["cfg"]).to(device).eval().requires_grad_(False)
        teacher.load_state_dict(ck["model"])
    lr = 3e-3 if d <= 128 and not teacher_name else 1e-3   # крупной модели и дистилляции нужен шаг поменьше
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.03)
    it = batches(data, ctx, 512, device)
    t0 = time.time()
    for step in range(1, steps + 1):
        x, y = next(it)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x).flatten(0, 1)
            loss = F.cross_entropy(logits, y.flatten())
            if teacher is not None:
                with torch.no_grad():
                    # без -inf: иначе 0 * inf в KL даёт NaN
                    t_logp = F.log_softmax(teacher(x).flatten(0, 1).float(), -1).clamp_min(-30)
                kd = F.kl_div(F.log_softmax(logits.float(), -1), t_logp, log_target=True, reduction="batchmean")
                loss = 0.3 * loss + 0.7 * kd
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 500 == 0 or step == steps:
            ev = evaluate(model, val, ctx, device)
            evs = " ".join(f"{k}={v:.3f}" for k, v in ev.items())
            print(f"step {step}/{steps} loss {loss.item()/math.log(2):.3f} bpc | val {evs} | {time.time()-t0:.0f}s", flush=True)
            torch.save({"cfg": (d, L, H, ctx), "vocab": VOCAB, "model": model.state_dict(), "step": step, "val": ev},
                       f"ckpt_{out_name}.pt")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "small", sys.argv[2] if len(sys.argv) > 2 else None)
