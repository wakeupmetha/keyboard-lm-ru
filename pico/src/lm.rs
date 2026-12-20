//! Модель small_long INT8 без кучи и std: тот же расчёт, что keyboard-lm-pc/src/model.rs.
//! Веса не разворачиваются: умножение int8 × int8 в int32. Где взять байты матрицы — решает Weights:
//! на ПК прямо из файла, на чипе — из RAM, куда DMA заранее подкачал их с flash.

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

/// Округление до ближайшего целого без float→int: x + 1.5·2^23 кладёт целое в младшие биты мантиссы
/// (|x| < 2^22). Одно сложение вместо roundf, clamp и перевода в целое — на чипе каждое по ~100 тактов.
fn round_i32(x: f32) -> i32 {
    ((x + 12_582_912.0).to_bits() as i32) - 0x4B40_0000
}

/// GELU по таблице с шагом 1/256 на [-8, 8], ближайший узел.
fn gelu(v: f32) -> f32 {
    let k = round_i32(v * 256.0) + 2048;
    if k < 0 {
        0.0
    } else if k > 4096 {
        v
    } else {
        GELU256[k as usize]
    }
}

/// exp(x) для x ≤ 0 по таблице с шагом 1/256 на [-16, 0].
pub fn exp_neg(x: f32) -> f32 {
    let k = round_i32(x * 256.0) + 4096;
    if k < 0 {
        0.0
    } else {
        EXP256[k.min(4096) as usize]
    }
}

/// Скалярное произведение векторов int8 длины HD.
fn dot8(a: &[i8], b: &[i8]) -> i32 {
    let mut acc = 0i32;
    for i in 0..HD {
        acc += a[i] as i32 * b[i] as i32;
    }
    acc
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

/// Матрица int8 [rows][cols], за ней масштаб каждой строки (float32), как пишет quantize.py.
pub struct Mat {
    pub qs: &'static [u8],
    pub rows: usize,
    pub cols: usize,
}

impl Mat {
    fn get(&self, r: usize, c: usize) -> f32 {
        self.qs[r * self.cols + c] as i8 as f32 * f32_at(&self.qs[self.rows * self.cols..], r)
    }
}

/// Откуда брать байты матрицы (int8 и масштабы подряд). next — какая матрица понадобится следом.
pub trait Weights {
    fn get<'a>(&'a mut self, m: &Mat, next: &Mat) -> &'a [u8];
}

/// Прямо из файла модели: на ПК и как запасной путь на чипе.
pub struct Direct;

impl Weights for Direct {
    fn get<'a>(&'a mut self, m: &Mat, _: &Mat) -> &'a [u8] {
        m.qs
    }
}

/// out = W·x, где x уже в int8 с общим масштабом xs; qs — int8 [out.len()][cols], за ними масштабы строк.
/// Код лежит в RAM, чтобы не делить кеш flash с весами.
#[inline(never)]
#[cfg_attr(target_os = "none", link_section = ".data.matvec")]
pub fn matvec(qs: &[u8], cols: usize, x: &[i8], xs: f32, out: &mut [f32]) {
    let n = cols;
    let rows = out.len();
    assert!(n % 8 == 0 && x.len() >= n && qs.len() >= rows * (n + 4));
    let s = &qs[rows * n..];
    for (r, o) in out.iter_mut().enumerate() {
        // Без проверок границ и по 8 за проход: на Cortex-M0+ итераторы с zip дают ~18 тактов на умножение.
        let mut acc = 0i32;
        unsafe {
            let w = qs.as_ptr().add(r * n) as *const i8;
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
        *o = acc as f32 * (f32_at(s, r) * xs);
    }
}

pub struct Layer {
    ln1_w: &'static [u8],
    ln1_b: &'static [u8],
    qkv: Mat,
    proj: Mat,
    ln2_w: &'static [u8],
    ln2_b: &'static [u8],
    fc: Mat,
    fc2: Mat,
}

pub struct Model {
    tok: Mat,
    pos: Mat,
    layers: [Layer; L],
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
        Mat { qs: self.take(rows * (cols + 4)), rows, cols }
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

    /// Матрицы в том порядке, в каком их берёт step: qkv, proj, fc, fc2 каждого слоя, потом tok.
    fn mat(&self, i: usize) -> &Mat {
        if i == 4 * L {
            return &self.tok;
        }
        let l = &self.layers[i / 4];
        [&l.qkv, &l.proj, &l.fc, &l.fc2][i % 4]
    }

    /// Умножение на i-ю матрицу; заодно Weights узнаёт, какая нужна следующей (после tok — снова первая).
    fn mv(&self, w: &mut impl Weights, i: usize, x: &[i8], xs: f32, out: &mut [f32]) {
        let m = self.mat(i);
        let qs = w.get(m, self.mat((i + 1) % (4 * L + 1)));
        prof(0, || matvec(qs, m.cols, x, xs, out));
    }

    /// Одна буква на позиции cache.len; логиты следующей — в logits.
    pub fn step(&self, w: &mut impl Weights, c: &mut Cache, id: usize, logits: &mut [f32; V]) {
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
            self.mv(w, li * 4, &q8[..D], s, &mut qkv);
            // Внимание на int8: ключи и значения в кеше — int8 с масштабом на голову, произведения целые,
            // веса softmax — целые с общим масштабом. Дробных операций на позицию ~6 вместо ~32.
            prof(1, || {
                for hh in 0..H {
                    let r = (li * CTX + t) * H + hh;
                    c.ks[r] = quant(&qkv[D + hh * HD..D + (hh + 1) * HD], &mut c.k[r * HD..(r + 1) * HD]);
                    c.vs[r] = quant(&qkv[2 * D + hh * HD..2 * D + (hh + 1) * HD], &mut c.v[r * HD..(r + 1) * HD]);
                }
                for hh in 0..H {
                    let mut qh = [0i8; HD];
                    let sq = quant(&qkv[hh * HD..(hh + 1) * HD], &mut qh) * scale;
                    let row = |j: usize| (li * CTX + j) * H + hh;
                    let mut mx = f32::MIN;
                    for j in 0..=t {
                        let r = row(j);
                        sc[j] = dot8(&qh, &c.k[r * HD..(r + 1) * HD]) as f32 * (sq * c.ks[r]);
                        if sc[j] > mx {
                            mx = sc[j];
                        }
                    }
                    let (mut sum, mut amax) = (0f32, 0f32);
                    for j in 0..=t {
                        let e = exp_neg(sc[j] - mx);
                        sum += e;
                        sc[j] = e * c.vs[row(j)];
                        if sc[j] > amax {
                            amax = sc[j];
                        }
                    }
                    let k = 32767.0 / amax.max(1e-30);
                    let mut acc = [0i32; HD];
                    for j in 0..=t {
                        let a = round_i32(sc[j] * k);
                        let r = row(j);
                        for (o, v) in acc.iter_mut().zip(&c.v[r * HD..(r + 1) * HD]) {
                            *o += a * *v as i32;
                        }
                    }
                    let f = 1.0 / (k * sum);
                    for (o, a) in att[hh * HD..(hh + 1) * HD].iter_mut().zip(&acc) {
                        *o = *a as f32 * f;
                    }
                }
            });
            let s = quant(&att, &mut q8);
            self.mv(w, li * 4 + 1, &q8[..D], s, &mut tmp);
            x.iter_mut().zip(&tmp).for_each(|(a, b)| *a += b);
            layer_norm(&x, l.ln2_w, l.ln2_b, &mut h);
            let s = quant(&h, &mut q8);
            self.mv(w, li * 4 + 2, &q8[..D], s, &mut mid);
            prof(2, || {
            for v in &mut mid {
                *v = gelu(*v);
            }
            });
            let s = quant(&mid, &mut q8);
            self.mv(w, li * 4 + 3, &q8, s, &mut tmp);
            x.iter_mut().zip(&tmp).for_each(|(a, b)| *a += b);
        }
        c.len += 1;
        let xc = x;
        layer_norm(&xc, self.lnf_w, self.lnf_b, &mut x);
        let s = quant(&x, &mut q8);
        self.mv(w, 4 * L, &q8[..D], s, logits);
    }
}

/// Округление вектора до int8 с общим масштабом, как act() на ПК и quant_act() в quantize.py.
fn quant(x: &[f32], out: &mut [i8]) -> f32 {
    // максимум модуля по битам: у неотрицательных float порядок битов совпадает с порядком чисел
    let mb = x.iter().fold(0u32, |m, v| m.max(v.to_bits() & 0x7fff_ffff));
    let s = f32::from_bits(mb).max(1e-8) / 127.0;
    let inv = 1.0 / s;
    for (o, v) in out.iter_mut().zip(x) {
        *o = round_i32(v * inv).clamp(-127, 127) as i8;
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

/// Ключи и значения всех позиций: int8 по головам [слой][позиция][голова][HD] и масштаб каждой головы.
pub struct Cache {
    pub k: [i8; L * CTX * D],
    pub v: [i8; L * CTX * D],
    pub ks: [f32; L * CTX * H],
    pub vs: [f32; L * CTX * H],
    pub len: usize,
}

pub static mut CACHE: Cache =
    Cache { k: [0; L * CTX * D], v: [0; L * CTX * D], ks: [0.0; L * CTX * H], vs: [0.0; L * CTX * H], len: 0 };

pub fn argmax(x: &[f32]) -> usize {
    (0..x.len()).fold(0, |b, i| if x[i] > x[b] { i } else { b })
}
