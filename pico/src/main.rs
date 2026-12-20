//! Замер small_long INT8 прямо на RP2040.
//! При старте прогоняет модель и запоминает отчёт; по USB-порту отдаёт его в ответ на любой байт.
//! Модель — в lm.rs (в RAM 264 КБ, модель 268 КБ, поэтому веса читаются прямо из flash).

#![no_std]
#![no_main]

use core::fmt::Write;
use panic_halt as _;
use rp2040_hal as hal;
use usb_device::{class_prelude::*, prelude::*};
use usbd_serial::SerialPort;

mod lm;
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

static mut RAM_FC: [u8; 4 * D * D] = [0; 4 * D * D];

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

fn bench(out: &mut Buf, timer: &hal::Timer, sys_hz: u32) {
    let now = || timer.get_counter().ticks();
    let (m, head) = match Model::load() {
        Ok(v) => v,
        Err(e) => {
            let _ = writeln!(out, "ошибка: {e}");
            return;
        }
    };
    let c = unsafe { &mut *core::ptr::addr_of_mut!(CACHE) };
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

    // 1. Совпадение с PyTorch на образце из файла модели.
    unsafe { *core::ptr::addr_of_mut!(PROF) = [0; 3] };
    c.len = 0;
    let t0 = now();
    let mut n = 0;
    for id in list(head, "ids") {
        m.step(c, id.parse().unwrap(), &mut logits);
        n += 1;
    }
    let dt = now() - t0;
    let err = list(head, "logits").zip(&logits).map(|(r, v)| libm::fabsf(r.parse::<f32>().unwrap() - v)).fold(0.0, f32::max);
    // На одном образце int8 чувствителен: крошечная разница меняет округление входа, и логиты сдвигаются на десятые.
    let _ = writeln!(out, "сверка с PyTorch на образце: расхождение логитов {err:.4}");
    let _ = writeln!(out, "шаг (одна буква), в среднем на {n} буквах: {:.2} мс", dt as f32 / n as f32 / 1000.0);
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

    // 1б. Качество на тексте: бит на символ, то же считает ПК на том же коде (lm.rs).
    let (mut bits, mut chars) = (0f32, 0);
    for line in TEST_TEXT.lines() {
        c.len = 0;
        m.step(c, 0, &mut logits);
        for id in line.chars().filter_map(|ch| m.id(ch)).take(CTX - 1) {
            let mx = logits.iter().cloned().fold(f32::MIN, f32::max);
            let sum: f32 = logits.iter().map(|v| libm::expf(v - mx)).sum();
            bits += libm::log2f(sum) - (logits[id] - mx) * core::f32::consts::LOG2_E;
            chars += 1;
            m.step(c, id, &mut logits);
        }
    }
    let _ = writeln!(out, "бит на символ на тестовом тексте: {:.4} ({chars} символов)", bits / chars as f32);

    // 1в. Во что упираются матрицы: fc всех слоёв из flash против копии в RAM, по одному проходу.
    let fc_ram = Mat { q: unsafe { (*core::ptr::addr_of_mut!(RAM_FC)).copy_from_slice(m.layers[0].fc.q); &*core::ptr::addr_of!(RAM_FC) }, s: m.layers[0].fc.s, cols: D };
    let (x8, mut o) = ([1i8; D], [0f32; 4 * D]);
    let t0 = now();
    for l in &m.layers {
        l.fc.matvec(&x8, 0.01, &mut o);
    }
    let flash = now() - t0;
    let t0 = now();
    for _ in 0..L {
        fc_ram.matvec(&x8, 0.01, &mut o);
    }
    let ram = now() - t0;
    let macs = (L * 4 * D * D) as f32;
    let _ = writeln!(
        out,
        "матрица из flash: {:.1} тактов на умножение, из RAM: {:.1}",
        flash as f32 * (sys_hz / 1_000_000) as f32 / macs,
        ram as f32 * (sys_hz / 1_000_000) as f32 / macs
    );

    // 2. Худший шаг: внимание по всему контексту.
    c.len = 0;
    for _ in 0..CTX - 1 {
        m.step(c, 1, &mut logits);
    }
    let t0 = now();
    m.step(c, 1, &mut logits);
    let _ = writeln!(out, "шаг на последней позиции контекста ({CTX}): {:.2} мс", (now() - t0) as f32 / 1000.0);

    // 3. Подсказка: контекст реплики и жадное дописывание слова.
    for text in ["привет, как де", "спасибо больш", "договорились, завтра в", "что ты сегодня дел"] {
        c.len = 0;
        let t0 = now();
        m.step(c, 0, &mut logits);
        for ch in text.chars() {
            if let Some(id) = m.id(ch) {
                m.step(c, id, &mut logits);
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
            m.step(c, id, &mut logits);
            if wn > 40 {
                break;
            }
        }
        let t2 = now();
        let word = core::str::from_utf8(&word[..wn]).unwrap_or("?");
        let _ = writeln!(
            out,
            "«{text}» → «{word}»: контекст {:.1} мс, дописать {:.1} мс",
            (t1 - t0) as f32 / 1000.0,
            (t2 - t1) as f32 / 1000.0
        );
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
    let mut report = Buf { b: [0; 4096], n: 0 };
    bench(&mut report, &timer, clocks.system_clock.freq().to_Hz());

    let bus = UsbBusAllocator::new(hal::usb::UsbBus::new(
        pac.USBCTRL_REGS,
        pac.USBCTRL_DPRAM,
        clocks.usb_clock,
        true,
        &mut pac.RESETS,
    ));
    let mut serial = SerialPort::new(&bus);
    let mut dev = UsbDeviceBuilder::new(&bus, UsbVidPid(0x2e8a, 0x000a))
        .strings(&[StringDescriptors::default().manufacturer("keyboard-lm").product("keyboard-lm bench").serial_number("1")])
        .unwrap()
        .device_class(usbd_serial::USB_CLASS_CDC)
        .build();

    loop {
        if !dev.poll(&mut [&mut serial]) {
            continue;
        }
        let mut buf = [0u8; 64];
        let n = match serial.read(&mut buf) {
            Ok(n) if n > 0 => n,
            _ => continue,
        };
        // «b» — перезагрузка в режим прошивки (диск RPI-RP2), чтобы перепрошивать без кнопки BOOTSEL.
        if buf[..n].contains(&b'b') {
            hal::rom_data::reset_to_usb_boot(0, 0);
        }
        // Любой байт с ПК — отдаём отчёт целиком, CRLF для терминалов.
        for line in report.b[..report.n].split(|&b| b == b'\n') {
            for part in [line, b"\r\n"] {
                let mut off = 0;
                while off < part.len() {
                    match serial.write(&part[off..]) {
                        Ok(k) => off += k,
                        Err(UsbError::WouldBlock) => {}
                        Err(_) => break,
                    }
                    dev.poll(&mut [&mut serial]);
                }
            }
        }
    }
}
