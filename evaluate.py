"""Проверка модели так, как её будет использовать клавиатура.

1. Подсказки: для набора начал фраз печатает, какое продолжение слова предложит модель.
2. Симуляция набора: «печатаем» реплики из проверочной части данных. После каждой буквы внутри
   слова модель жадно дописывает слово и показывает подсказку, только если уверена
   (вероятность всего продолжения >= порога). Верную подсказку принимаем одной клавишей.
   - экономия: доля нажатий, которые не пришлось делать;
   - точность: доля показанных подсказок, которые оказались верными (неверные раздражают).

Запуск: python evaluate.py small [ещё модели...]
"""
import sys
import torch
from train import CharGPT, STOI, VOCAB, encode_file

PROMPTS = ["привет, как де", "спасибо большое за по", "я сегодня не смогу при", "напиши, пожалуйста, ко",
           "давай встретимся зав", "что ты думаешь об этом предло", "извини, я опозд", "здравствуйте, подскаж",
           "ну короче я вчера посмот", "у меня сломался телеф", "скинь мне ссыл", "хорошего вечер"]
THRESHOLD = 0.35


@torch.no_grad()
def complete_word(model, text, max_len=20):
    """Жадно дописывает текущее слово; возвращает (продолжение, его вероятность)."""
    ids = [0] + [STOI[c] for c in text]
    out, p = "", 1.0
    for _ in range(max_len):
        probs = model(torch.tensor([ids[-model.ctx:]], device="cuda"))[0, -1].float().softmax(-1)
        nxt = probs.argmax().item()
        if not VOCAB[nxt].isalpha():
            break
        out += VOCAB[nxt]
        p *= probs[nxt].item()
        ids.append(nxt)
    return out, p


def simulate(model, lines):
    typed = saved = shown = correct = 0
    for line in lines:
        i = 0
        while i < len(line):
            end = i
            while end < len(line) and line[end].isalpha():
                end += 1
            if 0 < i < end and line[i - 1].isalpha():
                guess, p = complete_word(model, line[:i])
                if len(guess) > 1 and p >= THRESHOLD:
                    shown += 1
                    if guess == line[i:end]:
                        correct += 1
                        typed += 1                 # одна клавиша «принять»
                        saved += len(guess) - 1
                        i = end
                        continue
            typed += 1
            i += 1
    return saved / (saved + typed), correct / max(shown, 1)


def val_lines(name, n=250):
    arr = encode_file(name)
    tail = bytes(arr[int(len(arr) * 0.995):]).split(b"\0")[1:n * 2]
    return ["".join(VOCAB[b] for b in l) for l in tail if 10 < len(l) < 200][:n]


def main(names):
    sets = {"чаты": val_lines("ru_chat"), "пикабу": val_lines("ru_pikabu")}
    for name in names:
        ck = torch.load(f"ckpt_{name}.pt", map_location="cuda")
        model = CharGPT(*ck["cfg"]).cuda().eval()
        model.load_state_dict(ck["model"])
        params = sum(p.numel() for p in model.parameters())
        bpc = " ".join(f"{k}={v:.3f}" for k, v in ck["val"].items())
        print(f"\n== {name}: {params/1e3:.0f}K параметров, бит/символ {bpc}")
        print("   " + " | ".join(f"{p}{complete_word(model, p)[0]}" for p in PROMPTS))
        for label, lines in sets.items():
            s, acc = simulate(model, lines)
            print(f"   {label}: экономия {s:.1%}, верных подсказок {acc:.0%}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["small"])
