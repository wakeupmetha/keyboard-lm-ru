//! Подсказки small_long INT8 прямо на RP2040.
//! Ядро 0 принимает клавиши и сразу отдаёт их дальше — печать никогда не ждёт модель.
//! Ядро 1 гоняет движок (engine.rs): шаг модели на каждую букву, дописывание слова на паузе.
//! Пока клавиатура не подключена через плату, «клавиши» приходят текстом по USB-порту:
//!   буквы — набор, 0x08 — Backspace, 0x18 — сброс контекста, 0x05 — замеры, 0x02 — режим прошивки.
//! Ответы построчно: «k X» — клавиша пропущена, «s мкс пересборок» — шаг модели готов,
//! «h слово вероятность мс» — подсказка после паузы, «r мс» — контекст пересобран заранее на паузе.
//! Модель — в lm.rs (в RAM 264 КБ, модель 268 КБ, поэтому веса подкачиваются с flash через DMA).

#![no_std]
#![no_main]

use core::fmt::Write;
use panic_halt as _;
use rp2040_hal as hal;
use usb_device::{class_prelude::*, prelude::*};
use usbd_serial::SerialPort;

mod engine;
mod lm;
use engine::*;
use lm::*;

#[link_section = ".boot2"]
#[used]
pub static BOOT2: [u8; 256] = rp2040_boot2::BOOT_LOADER_W25Q080;

/// Отчёт в фиксированном буфере: кучи нет.
struct Buf {
    b: [u8; 4096],
    n: usize,
}

impl Write for Buf {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let end = (self.n + s.len()).min(self.b.len());
        self.b[self.n..end].copy_from_slice(&s.as_bytes()[..end - self.n]);
        self.n = end;
        Ok(())
    }
}

/// Подкачка матриц с flash в RAM через DMA (потоковое чтение XIP), пока ядро считает предыдущую:
/// из RAM умножение идёт заметно быстрее, а вся модель в RAM не влезает (264 КБ, из них 164 КБ — кеш контекста).
struct Dma {
    has: [usize; 2],     // адрес во flash матрицы, которая лежит (или едет) в буфере; 0 — пусто
    busy: Option<usize>, // буфер, в который сейчас идёт DMA
}

/// Самая большая матрица — fc: 256 строк × (64 байта + масштаб 4 байта); +2 слова на выравнивание.
const BUF_WORDS: usize = 4 * D * (D + 4) / 4 + 2;
static mut BUF: [[u32; BUF_WORDS]; 2] = [[0; BUF_WORDS]; 2];

// Регистры из даташита RP2040: канал DMA 0, управление XIP, порт потокового чтения XIP для DMA.
const DMA0: usize = 0x5000_0000;
const XIP_CTRL: usize = 0x1400_0000;
const XIP_AUX: u32 = 0x5040_0000;
const DREQ_XIP_STREAM: u32 = 37;

fn reg(a: usize) -> *mut u32 {
    a as *mut u32
}

impl Dma {
    fn new() -> Dma {
        unsafe {
            // DMA из сброса: RESETS, бит 2, через псевдоним «сбросить биты» (+0x3000)
            reg(0x4000_c000 + 0x3000).write_volatile(1 << 2);
            while reg(0x4000_c008).read_volatile() & (1 << 2) == 0 {}
        }
        Dma { has: [0; 2], busy: None }
    }

    fn wait(&mut self) {
        if self.busy.take().is_some() {
            unsafe { while reg(DMA0 + 0x0c).read_volatile() & (1 << 24) != 0 {} }
        }
    }

    /// Начать подкачку m в буфер b. Поток XIP читает только словами, поэтому начало выравниваем вниз.
    fn start(&mut self, m: &Mat, b: usize) {
        self.wait();
        let a = m.qs.as_ptr() as usize;
        let from = a & !3;
        let words = (a + m.qs.len() - from).div_ceil(4);
        unsafe {
            while reg(XIP_CTRL + 0x08).read_volatile() & 2 == 0 {
                reg(XIP_CTRL + 0x1c).read_volatile(); // остатки прошлого потока
            }
            reg(XIP_CTRL + 0x14).write_volatile(from as u32);
            reg(XIP_CTRL + 0x18).write_volatile(words as u32);
            reg(DMA0).write_volatile(XIP_AUX);
            reg(DMA0 + 0x04).write_volatile(core::ptr::addr_of_mut!(BUF[b]) as u32);
            reg(DMA0 + 0x08).write_volatile(words as u32);
            // EN, слова по 32 бита, адрес записи растёт, без цепочки (CHAIN_TO = 0, сам канал), темп задаёт XIP
            reg(DMA0 + 0x0c).write_volatile(1 | (2 << 2) | (1 << 5) | (DREQ_XIP_STREAM << 15));
        }
        self.has[b] = a;
        self.busy = Some(b);
    }
}

impl Weights for Dma {
    fn get<'a>(&'a mut self, m: &Mat, next: &Mat) -> &'a [u8] {
        let (a, na) = (m.qs.as_ptr() as usize, next.qs.as_ptr() as usize);
        let b = match self.has.iter().position(|&h| h == a) {
            Some(b) => b,
            None => {
                // промах (первый вызов или порядок сбился): грузим сейчас, не затирая уже едущую следующую
                let b = if self.has[0] == na { 1 } else { 0 };
                self.start(m, b);
                b
            }
        };
        if self.busy == Some(b) {
            self.wait();
        }
        if self.has[1 - b] != na {
            self.start(next, 1 - b);
        }
        let bytes = unsafe { core::slice::from_raw_parts(core::ptr::addr_of!(BUF[b]) as *const u8, BUF_WORDS * 4) };
        let off = a & 3;
        &bytes[off..off + m.qs.len()]
    }
}

/// Умножений на одну букву: qkv + proj + fc + fc2 в каждом слое и выходной слой.
const MACS: usize = L * (3 * D * D + D * D + 8 * D * D) + V * D;

/// Частота ядра. 200 МГц RP2040 держит официально, flash при этом идёт на 100 МГц.
const SYS_MHZ: u32 = 200;

/// Короткая проверка качества: реплики в духе чатов, на которых училась модель.
pub const TEST_TEXT: &str = "привет, как дела? давно не виделись
да нормально всё, работы много, а у тебя что нового
слушай, ты завтра сможешь подойти к трём часам
спасибо большое, ты очень помог, с меня кофе
я не знаю, что сказать, давай потом обсудим
кстати, ты видел новый фильм? говорят, очень хороший
мы договорились встретиться у метро в семь вечера
напиши мне, когда будешь дома, я переживаю
";

fn bench(out: &mut Buf, e: &mut Engine<Dma>, sys_hz: u32) {
    let now = || unsafe { lm::CLOCK() };
    let Ok((_, head)) = Model::load() else { return };
    let Engine { m, w, c, .. } = e;
    let mut logits = [0f32; V];
    let _ = writeln!(out, "keyboard-lm на RP2040, {} МГц, модель {} КБ", sys_hz / 1_000_000, MODEL.len() / 1024);

    // 0. Числа с плавающей точкой на этом чипе: процедуры из ROM и libm.
    use core::hint::black_box as bb;
    let _ = writeln!(
        out,
        "float→int из ROM: -1.5 → {} (надо -1); expf(-1.5) = {:.6} (надо 0.223130); erff(-0.7) = {:.6} (надо -0.677801)",
        hal::rom_data::float_funcs::float_to_int(bb(-1.5)),
        libm::expf(bb(-1.5)),
        libm::erff(bb(-0.7))
    );

    // 1. Совпадение с PyTorch на образце из файла модели; сначала веса прямо из flash, потом через DMA.
    c.len = 0;
    let t0 = now();
    for id in list(head, "ids") {
        m.step(&mut Direct, c, id.parse().unwrap(), &mut logits);
    }
    let direct = now().wrapping_sub(t0);
    unsafe { *core::ptr::addr_of_mut!(PROF) = [0; 3] };
    c.len = 0;
    let t0 = now();
    let mut n = 0;
    for id in list(head, "ids") {
        m.step(w, c, id.parse().unwrap(), &mut logits);
        n += 1;
    }
    let dt = now().wrapping_sub(t0);
    let err = list(head, "logits").zip(&logits).map(|(r, v)| libm::fabsf(r.parse::<f32>().unwrap() - v)).fold(0.0, f32::max);
    // На одном образце int8 чувствителен: крошечная разница меняет округление входа, и логиты сдвигаются на десятые.
    let _ = writeln!(out, "сверка с PyTorch на образце: расхождение логитов {err:.4}");
    let _ = writeln!(
        out,
        "шаг (одна буква), в среднем на {n} буквах: {:.2} мс (без DMA {:.2} мс)",
        dt as f32 / n as f32 / 1000.0,
        direct as f32 / n as f32 / 1000.0
    );
    let p = unsafe { *core::ptr::addr_of!(PROF) };
    let ms = |us: u32| us as f32 / n as f32 / 1000.0;
    let _ = writeln!(
        out,
        "  из них: матрицы {:.2} мс, внимание {:.2} мс, GELU {:.2} мс, остальное {:.2} мс",
        ms(p[0]),
        ms(p[1]),
        ms(p[2]),
        ms((dt as u32).saturating_sub(p[0] + p[1] + p[2]))
    );
    let _ = writeln!(out, "  матрицы: {:.1} тактов на умножение", p[0] as f32 * (sys_hz / 1_000_000) as f32 / (n * MACS) as f32);

    // 1б. Качество на тексте: бит на символ, то же считает ПК на том же коде (lm.rs).
    let (mut bits, mut chars) = (0f32, 0);
    for line in TEST_TEXT.lines() {
        c.len = 0;
        m.step(w, c, 0, &mut logits);
        for id in line.chars().filter_map(|ch| m.id(ch)).take(CTX - 1) {
            let mx = logits.iter().cloned().fold(f32::MIN, f32::max);
            let sum: f32 = logits.iter().map(|v| libm::expf(v - mx)).sum();
            bits += libm::log2f(sum) - (logits[id] - mx) * core::f32::consts::LOG2_E;
            chars += 1;
            m.step(w, c, id, &mut logits);
        }
    }
    let _ = writeln!(out, "бит на символ на тестовом тексте: {:.4} ({chars} символов)", bits / chars as f32);

    // 2. Худший шаг: внимание по всему контексту.
    c.len = 0;
    for _ in 0..CTX - 1 {
        m.step(w, c, 1, &mut logits);
    }
    let t0 = now();
    m.step(w, c, 1, &mut logits);
    let _ = writeln!(out, "шаг на последней позиции контекста ({CTX}): {:.2} мс", (now().wrapping_sub(t0)) as f32 / 1000.0);

    // 3. Подсказка: контекст реплики и жадное дописывание слова.
    for text in ["привет, как де", "спасибо больш", "договорились, завтра в", "что ты сегодня дел"] {
        c.len = 0;
        let t0 = now();
        m.step(w, c, 0, &mut logits);
        for ch in text.chars() {
            if let Some(id) = m.id(ch) {
                m.step(w, c, id, &mut logits);
            }
        }
        let t1 = now();
        let mut word = [0u8; 64];
        let mut wn = 0;
        while c.len < CTX {
            let id = argmax(&logits);
            let ch = m.vocab[id];
            if !ch.is_alphabetic() {
                break;
            }
            wn += ch.encode_utf8(&mut word[wn..]).len();
            m.step(w, c, id, &mut logits);
            if wn > 40 {
                break;
            }
        }
        let t2 = now();
        let word = core::str::from_utf8(&word[..wn]).unwrap_or("?");
        let _ = writeln!(
            out,
            "«{text}» → «{word}»: контекст {:.1} мс, дописать {:.1} мс",
            t1.wrapping_sub(t0) as f32 / 1000.0,
            t2.wrapping_sub(t1) as f32 / 1000.0
        );
    }
}

const BACKSPACE: u32 = 0x8000_0001;
const RESET: u32 = 0x8000_0002;
const BENCH: u32 = 0x8000_0003;
/// Ядро 1 → ядро 0: отчёт замеров готов в REPORT; иначе — номер ячейки MSGS и длина строки.
const MSG_REPORT: u32 = 0xFFFF_FFFF;
/// Пауза в наборе, после которой дописываем слово.
const PAUSE_US: u32 = 100_000;
/// Пауза подольше: человек задумался, можно заранее пересобрать почти полный контекст.
const TIDY_US: u32 = 300_000;

static mut REPORT: Buf = Buf { b: [0; 4096], n: 0 };
static mut MSGS: [[u8; 128]; 8] = [[0; 128]; 8];
static CORE1_STACK: hal::multicore::Stack<4096> = hal::multicore::Stack::new();

/// Строка ядру 0 через одну из 8 ячеек; ячеек столько же, сколько мест в FIFO, так что ядро 0 успевает её забрать.
fn msg(fifo: &mut hal::sio::SioFifo, slot: &mut usize, args: core::fmt::Arguments) {
    struct Cell<'a>(&'a mut [u8; 128], usize);
    impl Write for Cell<'_> {
        fn write_str(&mut self, s: &str) -> core::fmt::Result {
            let end = (self.1 + s.len()).min(128);
            self.0[self.1..end].copy_from_slice(&s.as_bytes()[..end - self.1]);
            self.1 = end;
            Ok(())
        }
    }
    let mut cell = Cell(unsafe { &mut (*core::ptr::addr_of_mut!(MSGS))[*slot] }, 0);
    let _ = cell.write_fmt(args);
    let len = cell.1;
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    fifo.write_blocking(*slot as u32 | (len as u32) << 8);
    *slot = (*slot + 1) % 8;
}

fn core1_main(sys_hz: u32) -> ! {
    let pac = unsafe { hal::pac::Peripherals::steal() };
    let mut sio = hal::Sio::new(pac.SIO);
    let fifo = &mut sio.fifo;
    let now = || unsafe { lm::CLOCK() };
    let mut slot = 0;
    let Ok((m, _)) = Model::load() else { loop {} };
    let mut e = Engine::new(m, Dma::new());
    let (mut last, mut hinted, mut tidied) = (now(), true, true);
    loop {
        if let Some(v) = fifo.read() {
            let t0 = now();
            match v {
                BENCH => {
                    let report = unsafe { &mut *core::ptr::addr_of_mut!(REPORT) };
                    report.n = 0;
                    bench(report, &mut e, sys_hz);
                    let _ = writeln!(report, "конец отчёта");
                    e.reset();
                    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
                    fifo.write_blocking(MSG_REPORT);
                    continue;
                }
                BACKSPACE => e.feed(Ev::Backspace),
                RESET => e.feed(Ev::Reset),
                v => {
                    if let Some(ch) = char::from_u32(v) {
                        e.feed(Ev::Char(ch));
                    }
                }
            }
            msg(fifo, &mut slot, format_args!("s {} {}", now().wrapping_sub(t0), e.rebuilds));
            (last, hinted, tidied) = (now(), false, false);
            continue;
        }
        if !hinted && now().wrapping_sub(last) >= PAUSE_US {
            hinted = true;
            let t0 = now();
            let mut w = ['\0'; RESERVE];
            let r = e.complete(&mut w, &mut || fifo.is_read_ready());
            if let Some((k, p)) = r {
                let mut word = [0u8; 4 * RESERVE];
                let mut n = 0;
                for ch in &w[..k] {
                    n += ch.encode_utf8(&mut word[n..]).len();
                }
                let word = core::str::from_utf8(&word[..n]).unwrap_or("?");
                msg(fifo, &mut slot, format_args!("h {word} {p:.2} {}", now().wrapping_sub(t0) / 1000));
            }
        }
        if hinted && !tidied && now().wrapping_sub(last) >= TIDY_US {
            tidied = true;
            let t0 = now();
            if e.tidy() {
                msg(fifo, &mut slot, format_args!("r {}", now().wrapping_sub(t0) / 1000));
            }
        }
    }
}

/// Байты UTF-8 по одному → символы.
struct Utf8 {
    b: [u8; 4],
    n: usize,
}

impl Utf8 {
    fn feed(&mut self, x: u8) -> Option<char> {
        if self.n == 0 && x < 0x80 {
            return Some(x as char);
        }
        self.b[self.n] = x;
        self.n += 1;
        match core::str::from_utf8(&self.b[..self.n]) {
            Ok(s) => {
                self.n = 0;
                s.chars().next()
            }
            Err(e) if e.error_len().is_none() && self.n < 4 => None,
            Err(_) => {
                self.n = 0;
                None
            }
        }
    }
}

/// Кольцо без кучи: очередь событий для ядра 1 и байты на отправку в USB.
struct Ring<T: Copy, const N: usize> {
    a: [T; N],
    head: usize,
    len: usize,
}

impl<T: Copy, const N: usize> Ring<T, N> {
    fn push(&mut self, v: T) {
        if self.len < N {
            self.a[(self.head + self.len) % N] = v;
            self.len += 1;
        }
    }
    fn pop(&mut self) -> Option<T> {
        (self.len > 0).then(|| {
            let v = self.a[self.head];
            self.head = (self.head + 1) % N;
            self.len -= 1;
            v
        })
    }
}

impl<const N: usize> Ring<u8, N> {
    fn text(&mut self, b: &[u8]) {
        for &x in b {
            if x == b'\n' {
                self.push(b'\r');
            }
            self.push(x);
        }
    }
}

#[hal::entry]
fn main() -> ! {
    let mut pac = hal::pac::Peripherals::take().unwrap();
    let mut watchdog = hal::Watchdog::new(pac.WATCHDOG);
    use hal::fugit::RateExtU32;
    let xosc = hal::xosc::setup_xosc_blocking(pac.XOSC, 12.MHz()).ok().unwrap();
    watchdog.enable_tick_generation(12);
    let mut clocks = hal::clocks::ClocksManager::new(pac.CLOCKS);
    // VCO 1200 МГц / 6 = 200 МГц (или / 5 = 240 МГц и т. д.)
    let pll_sys = hal::pll::setup_pll_blocking(
        pac.PLL_SYS,
        xosc.operating_frequency(),
        hal::pll::PLLConfig { vco_freq: (SYS_MHZ * 6).MHz(), refdiv: 1, post_div1: 6, post_div2: 1 },
        &mut clocks,
        &mut pac.RESETS,
    )
    .ok()
    .unwrap();
    let pll_usb = hal::pll::setup_pll_blocking(
        pac.PLL_USB,
        xosc.operating_frequency(),
        hal::pll::common_configs::PLL_USB_48MHZ,
        &mut clocks,
        &mut pac.RESETS,
    )
    .ok()
    .unwrap();
    clocks.init_default(&xosc, &pll_sys, &pll_usb).ok().unwrap();
    let timer = hal::Timer::new(pac.TIMER, &mut pac.RESETS, &clocks);
    unsafe { lm::CLOCK = || (*hal::pac::TIMER::ptr()).timerawl().read().bits() };

    use hal::Clock;
    let sys_hz = clocks.system_clock.freq().to_Hz();
    let _ = timer;
    let mut sio = hal::Sio::new(pac.SIO);
    {
        let mut mc = hal::multicore::Multicore::new(&mut pac.PSM, &mut pac.PPB, &mut sio.fifo);
        let cores = mc.cores();
        cores[1].spawn(CORE1_STACK.take().unwrap(), move || core1_main(sys_hz)).ok().unwrap();
    }
    let fifo = &mut sio.fifo;

    let bus = UsbBusAllocator::new(hal::usb::UsbBus::new(
        pac.USBCTRL_REGS,
        pac.USBCTRL_DPRAM,
        clocks.usb_clock,
        true,
        &mut pac.RESETS,
    ));
    let mut serial = SerialPort::new(&bus);
    let mut dev = UsbDeviceBuilder::new(&bus, UsbVidPid(0x2e8a, 0x000a))
        .strings(&[StringDescriptors::default().manufacturer("keyboard-lm").product("keyboard-lm").serial_number("1")])
        .unwrap()
        .device_class(usbd_serial::USB_CLASS_CDC)
        .build();

    let mut events: Ring<u32, 256> = Ring { a: [0; 256], head: 0, len: 0 };
    let mut out: Ring<u8, 8192> = Ring { a: [0; 8192], head: 0, len: 0 };
    let mut utf = Utf8 { b: [0; 4], n: 0 };
    loop {
        dev.poll(&mut [&mut serial]);
        // 1. Клавиши с ПК: сразу «пропускаем» (k X) и ставим в очередь ядру 1.
        let mut buf = [0u8; 64];
        if let Ok(n) = serial.read(&mut buf) {
            for &b in &buf[..n] {
                match b {
                    0x02 => hal::rom_data::reset_to_usb_boot(0, 0),
                    0x05 => events.push(BENCH),
                    0x08 | 0x7f => {
                        events.push(BACKSPACE);
                        out.text(b"k BS\n");
                    }
                    0x18 => events.push(RESET),
                    b'\r' => {}
                    b => {
                        if let Some(ch) = utf.feed(b) {
                            events.push(ch as u32);
                            let mut e = [0u8; 4];
                            out.text(b"k ");
                            out.text(if ch == '\n' { b"NL" } else { ch.encode_utf8(&mut e).as_bytes() });
                            out.text(b"\n");
                        }
                    }
                }
            }
        }
        // 2. Очередь — ядру 1, сколько влезет в FIFO.
        while events.len > 0 && fifo.is_write_ready() {
            fifo.write(events.pop().unwrap());
        }
        // 3. Ответы ядра 1.
        while let Some(v) = fifo.read() {
            core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
            if v == MSG_REPORT {
                let r = unsafe { &*core::ptr::addr_of!(REPORT) };
                out.text(&r.b[..r.n]);
            } else {
                let cell = unsafe { &(*core::ptr::addr_of!(MSGS))[(v & 0xff) as usize] };
                out.text(&cell[..(v >> 8) as usize]);
                out.text(b"\n");
            }
        }
        // 4. В USB — сколько примет, не ждём.
        while out.len > 0 {
            let start = out.head;
            let n = out.len.min(8192 - start);
            match serial.write(&out.a[start..start + n]) {
                Ok(k) if k > 0 => {
                    out.head = (out.head + k) % 8192;
                    out.len -= k;
                }
                _ => break,
            }
        }
    }
}
