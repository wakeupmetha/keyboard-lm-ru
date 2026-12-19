"""Собирает русский корпус для символьной модели клавиатуры.

Источники:
- WildChat-1M: реплики пользователей на русском (то, что люди реально печатают в чатах).
- Pikabu (1 шард): посты и комментарии, разговорный русский.
- Русская Википедия: грамотный текст, немного, для словаря.
Результат: data/ru_chat.txt, data/ru_pikabu.txt, data/ru_wiki.txt (по строке на реплику/абзац).
"""
import io, json, re, sys
from pathlib import Path
import pyarrow.parquet as pq
import zstandard
from huggingface_hub import hf_hub_download
from datasets import load_dataset

OUT = Path("data")
CYR = re.compile(r"[а-яё]", re.I)


def clean(s):
    # Убираем разметку и мусор, оставляем строки, где есть кириллица.
    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"[*_#>`\[\]|]+", " ", s)
    for line in s.splitlines():
        line = " ".join(line.split())
        if len(line) >= 8 and len(CYR.findall(line)) >= len(line) * 0.5:
            yield line


def wildchat():
    n = 0
    with open(OUT / "ru_chat.txt", "w", encoding="utf-8") as f:
        for i in range(14):
            p = hf_hub_download("allenai/WildChat-1M", f"data/train-{i:05d}-of-00014.parquet", repo_type="dataset")
            t = pq.read_table(p, columns=["language", "conversation"]).to_pylist()
            for row in t:
                if row["language"] != "Russian":
                    continue
                for turn in row["conversation"]:
                    if turn["role"] == "user" and len(turn["content"]) < 2000:
                        for line in clean(turn["content"]):
                            f.write(line + "\n"); n += 1
            print(f"wildchat shard {i}: {n} lines", flush=True)


def collect_text(obj, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if "text" in k:
                collect_text_values(v, out)
            elif isinstance(v, (dict, list)):
                collect_text(v, out)
    elif isinstance(obj, list):
        for v in obj:
            collect_text(v, out)


def collect_text_values(v, out):
    if isinstance(v, str):
        out.append(v)
    elif isinstance(v, list):
        for x in v:
            collect_text_values(x, out)


def pikabu(max_bytes=400_000_000):
    p = hf_hub_download("IlyaGusev/pikabu", "00.jsonl.zst", repo_type="dataset")
    written = 0
    with open(p, "rb") as raw, open(OUT / "ru_pikabu.txt", "w", encoding="utf-8") as f:
        reader = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(raw), encoding="utf-8")
        for i, line in enumerate(reader):
            rec = json.loads(line)
            if i == 0:
                print("pikabu keys:", list(rec.keys()), flush=True)
            texts = []
            collect_text(rec, texts)
            for t in texts:
                for l in clean(t):
                    f.write(l + "\n"); written += len(l.encode()) + 1
            if written > max_bytes:
                break
    print(f"pikabu: {written/1e6:.0f} MB", flush=True)


def wiki(max_bytes=150_000_000):
    ds = load_dataset("wikimedia/wikipedia", "20231101.ru", split="train", streaming=True)
    written = 0
    with open(OUT / "ru_wiki.txt", "w", encoding="utf-8") as f:
        for row in ds:
            for l in clean(row["text"]):
                if len(l) > 40:
                    f.write(l + "\n"); written += len(l.encode()) + 1
            if written > max_bytes:
                break
    print(f"wiki: {written/1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for step in sys.argv[1:] or ["wildchat", "pikabu", "wiki"]:
        globals()[step]()
