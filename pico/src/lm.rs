//! Модель small_long INT8 без кучи и std: тот же расчёт, что keyboard-lm-pc/src/model.rs.
//! Веса не разворачиваются: умножение int8 × int8 в int32 читает матрицы прямо из flash.

/// Часы в мкс для замера частей шага; прошивка подставляет таймер, на ПК всегда 0.
pub static mut CLOCK: fn() -> u32 = || 0;
/// Сумма мкс: 0 — умножения на матрицы, 1 — внимание, 2 — GELU.
pub static mut PROF: [u32; 3] = [0; 3];

fn prof<R>(i: usize, f: impl FnOnce() -> R) -> R {
    let clock = unsafe { CLOCK };
    let t = clock();
    let r = f();
    unsafe { (*core::ptr::addr_of_mut!(PROF))[i] += clock().wrapping_sub(t) };
    r
}

include!(concat!(env!("OUT_DIR"), "/tables.rs"));

/// Таблица с шагом 1/64 от lo, линейная интерполяция; индекс всегда ≥ 0, так что float→int из ROM не мешает.
fn lut(t: &[f32; 1025], lo: f32, x: f32) -> f32 {
    let f = (x - lo) * 64.0;
    if f <= 0.0 {
        return t[0];
    }
    if f >= 1024.0 {
        return t[1024];
    }
    let i = f as usize;
    t[i] + (f - i as f32) * (t[i + 1] - t[i])
}

pub static MODEL: &[u8] = include_bytes!("../../model_small_long_int8.bin");

pub const D: usize = 64;
pub const L: usize = 5;
pub const H: usize = 4;
pub const CTX: usize = 64;
pub const V: usize = 83;
pub const HD: usize = D / H;

fn f32_at(b: &[u8], i: usize) -> f32 {
    f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])
}

/// Матрица int8 [rows][cols] и масштаб каждой строки (float32), как пишет quantize.py.
pub struct Mat {
    pub q: &'static [u8],
    pub s: &'static [u8],
    pub cols: usize,
}

impl Mat {
    fn get(&self, r: usize, c: usize) -> f32 {
        self.q[r * self.cols + c] as i8 as f32 * f32_at(self.s, r)
    }

    /// out = W·x, где x уже в int8 с общим масштабом xs.
    /// Код лежит в RAM: веса идут через кеш flash и иначе вытесняли бы из него сам цикл.
    #[inline(never)]
    #[cfg_attr(target_os = "none", link_section = ".data.matvec")]
    pub fn matvec(&self, x: &[i8], xs: f32, out: &mut [f32]) {
        let n = self.cols;
        assert!(n % 8 == 0 && x.len() >= n && self.q.len() >= out.len() * n);
        for (r, o) in out.iter_mut().enumerate() {
            // Без проверок границ и по 8 за проход: на Cortex-M0+ итераторы с zip дают ~18 тактов на умножение.
            let mut acc = 0i32;
            unsafe {
                let w = self.q.as_ptr().add(r * n) as *const i8;
                let v = x.as_ptr();
                let mut j = 0;
                while j < n {
                    acc += *w.add(j) as i32 * *v.add(j) as i32
                        + *w.add(j + 1) as i32 * *v.add(j + 1) as i32
                        + *w.add(j + 2) as i32 * *v.add(j + 2) as i32
                        + *w.add(j + 3) as i32 * *v.add(j + 3) as i32
                        + *w.add(j + 4) as i32 * *v.add(j + 4) as i32
                        + *w.add(j + 5) as i32 * *v.add(j + 5) as i32
                        + *w.add(j + 6) as i32 * *v.add(j + 6) as i32
                        + *w.add(j + 7) as i32 * *v.add(j + 7) as i32;
                    j += 8;
                }
            }
            *o = acc as f32 * (f32_at(self.s, r) * xs);
        }
    }
}

pub struct Layer {
    ln1_w: &'static [u8],
    ln1_b: &'static [u8],
    qkv: Mat,
    proj: Mat,
    ln2_w: &'static [u8],
    ln2_b: &'static [u8],
    pub fc: Mat,
    fc2: Mat,
}

pub struct Model {
    tok: Mat,
    pos: Mat,
    pub layers: [Layer; L],
    lnf_w: &'static [u8],
    lnf_b: &'static [u8],
    pub vocab: [char; V],
}

struct Rd(usize);

impl Rd {
    fn take(&mut self, n: usize) -> &'static [u8] {
        let s = &MODEL[self.0..self.0 + n];
        self.0 += n;
        s
    }
    fn mat(&mut self, rows: usize, cols: usize) -> Mat {
        let q = self.take(rows * cols);
        Mat { q, s: self.take(4 * rows), cols }
    }
    fn vec(&mut self) -> &'static [u8] {
        self.take(4 * D)
    }
}

/// Кусок заголовка после `"key": `.
fn after<'a>(head: &'a str, key: &str) -> &'a str {
    let mut pat = [0u8; 32];
    let p = &mut pat[..key.len() + 4];
    p[0] = b'"';
    p[1..=key.len()].copy_from_slice(key.as_bytes());
    p[key.len() + 1..].copy_from_slice(b"\": ");
    let p = core::str::from_utf8(p).unwrap();
    let i = head.find(p).expect("нет ключа");
    &head[i + p.len()..]
}

fn num(head: &str, key: &str) -> usize {
    let s = after(head, key);
    let end = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    s[..end].parse().unwrap()
}

/// Числа из `"key": [a, b, ...]` по очереди.
pub fn list<'a>(head: &'a str, key: &str) -> impl Iterator<Item = &'a str> {
    let s = &after(head, key)[1..];
    s[..s.find(']').unwrap()].split(", ")
}

impl Model {
    pub fn load() -> Result<(Model, &'static str), &'static str> {
        let nl = MODEL.iter().position(|&b| b == b'\n').ok_or("нет заголовка")?;
        let head = core::str::from_utf8(&MODEL[..nl]).map_err(|_| "заголовок не utf-8")?;
        if (num(head, "d"), num(head, "layers"), num(head, "heads"), num(head, "ctx")) != (D, L, H, CTX) {
            return Err("размеры модели не совпали с прошивкой");
        }
        let mut vocab = ['?'; V];
        let mut n = 0;
        let mut chars = after(head, "vocab")[1..].chars();
        while let Some(c) = chars.next() {
            let c = match c {
                '"' => break,
                '\\' => match chars.next() {
                    Some('n') => '\n',
                    Some(e) => e,
                    None => break,
                },
                c => c,
            };
            if n == V {
                return Err("словарь длиннее, чем ждёт прошивка");
            }
            vocab[n] = c;
            n += 1;
        }
        if n != V {
            return Err("словарь короче, чем ждёт прошивка");
        }
        let mut r = Rd(nl + 1);
        let tok = r.mat(V, D);
        let pos = r.mat(CTX, D);
        let layers = core::array::from_fn(|_| Layer {
            ln1_w: r.vec(),
            ln1_b: r.vec(),
            qkv: r.mat(3 * D, D),
            proj: r.mat(D, D),
            ln2_w: r.vec(),
            ln2_b: r.vec(),
            fc: r.mat(4 * D, D),
            fc2: r.mat(D, 4 * D),
        });
        let lnf_w = r.vec();
        let lnf_b = r.vec();
        if r.0 != MODEL.len() {
            return Err("размер файла модели не совпал");
        }
        Ok((Model { tok, pos, layers, lnf_w, lnf_b, vocab }, head))
    }

    pub fn id(&self, c: char) -> Option<usize> {
        self.vocab.iter().position(|&v| v == c)
    }

    /// Одна буква на позиции cache.len; логиты следующей — в logits.
    pub fn step(&self, c: &mut Cache, id: usize, logits: &mut [f32; V]) {
        let t = c.len;
        let mut x = [0f32; D];
        for (i, v) in x.iter_mut().enumerate() {
            *v = self.tok.get(id, i) + self.pos.get(t, i);
        }
        let scale = 1.0 / libm::sqrtf(HD as f32);
        let (mut h, mut att, mut tmp) = ([0f32; D], [0f32; D], [0f32; D]);
        let mut qkv = [0f32; 3 * D];
        let mut mid = [0f32; 4 * D];
        let mut q8 = [0i8; 4 * D];
        let mut sc = [0f32; CTX];
        for (li, l) in self.layers.iter().enumerate() {
            layer_norm(&x, l.ln1_w, l.ln1_b, &mut h);
            let s = quant(&h, &mut q8);
            prof(0, || l.qkv.matvec(&q8[..D], s, &mut qkv));
            prof(1, || {
            let base = li * CTX * D;
            c.k[base + t * D..base + (t + 1) * D].copy_from_slice(&qkv[D..2 * D]);
            c.v[base + t * D..base + (t + 1) * D].copy_from_slice(&qkv[2 * D..]);
            for hh in 0..H {
                let q = &qkv[hh * HD..(hh + 1) * HD];
                let mut mx = f32::MIN;
                for j in 0..=t {
                    let k = &c.k[base + j * D + hh * HD..][..HD];
                    sc[j] = q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale;
                    mx = mx.max(sc[j]);
                }
                let mut sum = 0.0;
                for v in &mut sc[..=t] {
                    *v = lut(&EXP, -16.0, *v - mx);
                    sum += *v;
                }
                let out = &mut att[hh * HD..(hh + 1) * HD];
                out.fill(0.0);
                for j in 0..=t {
                    let w = sc[j] / sum;
                    for (o, v) in out.iter_mut().zip(&c.v[base + j * D + hh * HD..][..HD]) {
                        *o += w * v;
                    }
                }
            }
            });
            let s = quant(&att, &mut q8);
            prof(0, || l.proj.matvec(&q8[..D], s, &mut tmp));
            x.iter_mut().zip(&tmp).for_each(|(a, b)| *a += b);
            layer_norm(&x, l.ln2_w, l.ln2_b, &mut h);
            let s = quant(&h, &mut q8);
            prof(0, || l.fc.matvec(&q8[..D], s, &mut mid));
            prof(2, || {
            for v in &mut mid {
                *v = if *v >= 8.0 { *v } else { lut(&GELU, -8.0, *v) };
            }
            });
            let s = quant(&mid, &mut q8);
            prof(0, || l.fc2.matvec(&q8, s, &mut tmp));
            x.iter_mut().zip(&tmp).for_each(|(a, b)| *a += b);
        }
        c.len += 1;
        let xc = x;
        layer_norm(&xc, self.lnf_w, self.lnf_b, &mut x);
        let s = quant(&x, &mut q8);
        prof(0, || self.tok.matvec(&q8[..D], s, logits));
    }
}

/// Округление вектора до int8 с общим масштабом, как act() на ПК и quant_act() в quantize.py.
fn quant(x: &[f32], out: &mut [i8]) -> f32 {
    let s = x.iter().fold(0.0f32, |m, v| m.max(libm::fabsf(*v))).max(1e-8) / 127.0;
    let inv = 1.0 / s;
    for (o, v) in out.iter_mut().zip(x) {
        // roundf до целого: дальше float→int точен даже в ROM
        *o = libm::roundf(v * inv).clamp(-127.0, 127.0) as i8;
    }
    s
}

fn layer_norm(x: &[f32], w: &[u8], b: &[u8], out: &mut [f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / libm::sqrtf(var + 1e-5);
    for i in 0..x.len() {
        out[i] = (x[i] - mean) * inv * f32_at(w, i) + f32_at(b, i);
    }
}

pub struct Cache {
    pub k: [f32; L * CTX * D],
    pub v: [f32; L * CTX * D],
    pub len: usize,
}

pub static mut CACHE: Cache = Cache { k: [0.0; L * CTX * D], v: [0.0; L * CTX * D], len: 0 };

pub fn argmax(x: &[f32]) -> usize {
    (0..x.len()).fold(0, |b, i| if x[i] > x[b] { i } else { b })
}
