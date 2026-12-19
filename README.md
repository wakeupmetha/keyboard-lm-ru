# keyboard-lm-ru

Маленькая символьная языковая модель на русском, чтобы клавиатура сама дописывала слова и исправляла опечатки.
Модель для чипа весит 267 КБ (INT8) и рассчитана на RP2040 (Raspberry Pi Pico).

## Откуда идея
- [makes-sense/keyboard](https://huggingface.co/spaces/makes-sense/keyboard): языковая модель на 36 КБ внутри механической клавиатуры, на английском. Отсюда сама идея.
- [scholzri/rainy75-zmk](https://github.com/scholzri/rainy75-zmk): открытая прошивка ZMK для Wobkey Rainy 75 Pro, на которой такое можно запустить прямо в клавиатуре.

Мы сделали свою модель и обучили её на русском.

## Данные
- [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M): русские реплики пользователей из чатов.
- [Пикабу](https://huggingface.co/datasets/IlyaGusev/pikabu): посты и комментарии, один шард.
- [Русская Википедия](https://huggingface.co/datasets/wikimedia/wikipedia): дамп 20231101.ru.

## Модели
Файлы лежат в [релизах](../../releases/latest).

| Файл | Параметры | Для чего |
|---|---|---|
| `model_small_long_int8.bin` | 257K, 267 КБ | для чипа (RP2040) |
| `model_small_long.bin` | 257K, float32 | та же модель без сжатия |
| `model_base.bin` | 1.2M | для ПК и RP2350 |
| `words.txt` | 300K словоформ | словарь для исправления опечаток |
| `*.pt` | — | чекпоинты PyTorch для дообучения |

Модель small_long в INT8 экономит 13.5% нажатий на репликах из чатов, 41% её подсказок верные.

## Обучение
```
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/Scripts/python.exe datasets zstandard
python prepare_data.py           # скачать и почистить корпус в data/
python train.py small_long       # обучение, чекпоинт ckpt_small_long.pt
python evaluate.py small_long    # экономия нажатий и точность подсказок
python quantize.py small_long    # INT8 для чипа
python build_dict.py             # словарь words.txt
```

## Что дальше
- **Raspberry Pi Pico:** гайд по сборке переходника между клавиатурой и ПК и прошивка — скоро здесь.
- **Прошивка внутри клавиатуры:** у нас нет подходящей клавиатуры, чтобы проверить это самим. Если у тебя Rainy 75 Pro или другая клавиатура на ZMK/QMK и хочешь попробовать — открывай issue.

## Для клавиатур без своей прошивки
[keyboard-lm-pc](https://github.com/wakeupmetha/keyboard-lm-pc) — побочный проект: программа для Windows делает то же самое на компьютере.
