"""Словарь словоформ для исправления опечаток: слово и сколько раз оно встретилось в корпусе.

Берём уже закодированный корпус (data/*.u8), режем на слова из букв, оставляем частые.
Результат: words.txt, строки «слово<TAB>частота», по убыванию частоты.
"""
import re
from collections import Counter
from train import VOCAB, encode_file, SOURCES

MIN_COUNT = 5
MAX_WORDS = 300_000
FROM_BYTE = {i: c for i, c in enumerate(VOCAB)}   # номер в словаре -> символ, одним translate


def main():
    counts = Counter()
    word = re.compile(r"[а-яёa-z]{2,}")
    for name in SOURCES:
        arr = encode_file(name)
        step = 50_000_000
        for i in range(0, len(arr), step):
            chunk = arr[i:i + step].tobytes().decode("latin-1").translate(FROM_BYTE)
            counts.update(word.findall(chunk))
        print(name, len(counts), flush=True)
    with open("words.txt", "w", encoding="utf-8") as f:
        for w, c in counts.most_common(MAX_WORDS):
            if c < MIN_COUNT:
                break
            f.write(f"{w}\t{c}\n")


if __name__ == "__main__":
    main()
