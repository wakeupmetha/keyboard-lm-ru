//! Движок подсказок поверх модели: контекст растёт на одну букву за нажатие, Backspace откатывает кеш
//! без пересчёта, дописывание слова считается на паузе и бросается, как только пришла новая клавиша.
//! Без железа: на чипе крутится на ядре 1, на ПК — в проверке.

use crate::lm::*;

/// Столько позиций контекста держим свободными под дописывание (длиннее хвосты слов редки).
pub const RESERVE: usize = 12;
/// Столько последних букв берём в контекст, когда собираем его заново на паузе.
pub const KEEP: usize = 24;
/// А столько — когда кеш кончился посреди набора: вдвое быстрее, полный контекст дособерём на паузе.
const KEEP_FAST: usize = 12;
const HIST: usize = 256;
/// За сколько букв до вынужденной пересборки уже стоит пересобрать контекст на паузе.
const SOON: usize = 10;

pub enum Ev {
    Char(char),
    Backspace,
    Reset,
}

/// Логиты после каждой позиции: после Backspace предсказание берётся отсюда, без пересчёта.
static mut LOGITS: [[f32; V]; CTX] = [[0.0; V]; CTX];

pub struct Engine<W: Weights> {
    pub m: Model,
    pub w: W,
    pub c: &'static mut Cache,
    logits: &'static mut [[f32; V]; CTX],
    /// Набранные буквы (номера в словаре модели); в кеше — hist[from..n] после стартового символа.
    hist: [u8; HIST],
    n: usize,
    from: usize,
    /// Последняя пересборка была короткой: на паузе стоит собрать полный контекст.
    short: bool,
    pub rebuilds: u32,
}

impl<W: Weights> Engine<W> {
    /// Берёт общий кеш и таблицу логитов: движок один на прошивку.
    pub fn new(m: Model, w: W) -> Self {
        let c = unsafe { &mut *core::ptr::addr_of_mut!(CACHE) };
        let logits = unsafe { &mut *core::ptr::addr_of_mut!(LOGITS) };
        let mut e = Engine { m, w, c, logits, hist: [0; HIST], n: 0, from: 0, short: false, rebuilds: 0 };
        e.reset();
        e
    }

    pub fn reset(&mut self) {
        self.n = 0;
        self.from = 0;
        self.c.len = 0;
        self.push(0);
    }

    fn push(&mut self, id: usize) {
        let p = self.c.len;
        self.m.step(&mut self.w, self.c, id, &mut self.logits[p]);
    }

    /// Контекст заново из последних keep букв: когда кеш кончился или Backspace ушёл за его начало.
    fn rebuild(&mut self, keep: usize) {
        self.from = self.n - self.n.min(keep);
        self.short = keep < KEEP && self.from > 0;
        self.c.len = 0;
        self.push(0);
        for i in self.from..self.n {
            self.push(self.hist[i] as usize);
        }
        self.rebuilds += 1;
    }

    /// Одно событие клавиатуры: обычно один шаг модели, Backspace — ни одного.
    pub fn feed(&mut self, ev: Ev) {
        match ev {
            Ev::Reset => {
                self.reset();
                self.rebuilds = 0;
            }
            Ev::Char(ch) => {
                let ch = ch.to_lowercase().next().unwrap_or(ch);
                let Some(id) = self.m.id(ch) else { return };
                if self.n == HIST {
                    self.hist.copy_within(HIST / 2.., 0);
                    self.n -= HIST / 2;
                    self.from -= HIST / 2; // в кеше ≤ CTX букв, так что from ≥ HIST / 2
                }
                self.hist[self.n] = id as u8;
                self.n += 1;
                if self.c.len >= CTX - RESERVE {
                    self.rebuild(KEEP_FAST);
                } else {
                    self.push(id);
                }
            }
            Ev::Backspace => {
                if self.n == 0 {
                    return;
                }
                self.n -= 1;
                if self.n > self.from || self.from == 0 {
                    self.c.len -= 1; // стёртая буква была последней в кеше
                } else {
                    self.rebuild(KEEP_FAST); // в кеше не осталось набранных букв, а раньше они были
                }
            }
        }
    }

    /// На паузе: пересобрать контекст, если кеш скоро кончится или последняя пересборка была короткой.
    pub fn tidy(&mut self) -> bool {
        let need = (self.c.len >= CTX - RESERVE - SOON && self.n > KEEP) || self.short;
        if need {
            self.rebuild(KEEP);
        }
        need
    }

    /// Логиты следующей буквы после всего набранного.
    #[allow(dead_code)]
    pub fn logits(&self) -> &[f32; V] {
        &self.logits[self.c.len - 1]
    }

    /// Набранный текст из кеша (для проверки на ПК).
    #[allow(dead_code)]
    pub fn typed(&self) -> impl Iterator<Item = char> + '_ {
        self.hist[..self.n].iter().map(|&i| self.m.vocab[i as usize])
    }

    /// Жадно дописать текущее слово. cancel() спрашивается перед каждым шагом модели:
    /// true — пришла клавиша, бросаем. Кеш после этого как до вызова.
    /// Возвращает число букв в out и вероятность всего дописанного.
    pub fn complete(&mut self, out: &mut [char; RESERVE], cancel: &mut impl FnMut() -> bool) -> Option<(usize, f32)> {
        if self.n == 0 || !self.m.vocab[self.hist[self.n - 1] as usize].is_alphabetic() {
            return None;
        }
        let len0 = self.c.len;
        let (mut k, mut p) = (0, 1.0f32);
        let done = loop {
            if k == RESERVE || self.c.len >= CTX {
                break true;
            }
            let lg = &self.logits[self.c.len - 1];
            let id = argmax(lg);
            let ch = self.m.vocab[id];
            if !ch.is_alphabetic() {
                break true;
            }
            // вероятность argmax: 1 / Σ exp(l_j − l_max)
            p /= lg.iter().map(|&l| exp_neg(l - lg[id])).sum::<f32>();
            out[k] = ch;
            k += 1;
            if cancel() {
                break false;
            }
            self.push(id);
        };
        self.c.len = len0;
        if done && k > 0 {
            Some((k, p))
        } else {
            None
        }
    }
}
