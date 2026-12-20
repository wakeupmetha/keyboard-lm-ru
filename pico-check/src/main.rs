//! cargo run --release: Backspace, прерванное дописывание и пересборки контекста не портят кеш.
#[path = "../../pico/src/lm.rs"]
#[allow(dead_code, static_mut_refs)]
mod lm;
#[path = "../../pico/src/engine.rs"]
#[allow(dead_code, static_mut_refs)]
mod engine;
use engine::*;
use lm::*;

fn typ(e: &mut Engine<Direct>, s: &str) {
    for ch in s.chars() {
        e.feed(if ch == '\u{8}' { Ev::Backspace } else { Ev::Char(ch) });
    }
}
fn hint(e: &mut Engine<Direct>) -> String {
    let mut w = ['\0'; RESERVE];
    match e.complete(&mut w, &mut || false) {
        Some((k, p)) => format!("{} ({:.2})", w[..k].iter().collect::<String>(), p),
        None => "—".into(),
    }
}

fn main() {
    let (m, _) = Model::load().unwrap();
    let mut e = Engine::new(m, Direct);
    // 1. Backspace откатывает кеш точно: логиты как будто стёртого не было
    typ(&mut e, "привет, как де");
    let want = *e.logits();
    let len = e.c.len;
    typ(&mut e, "лаю\u{8}\u{8}\u{8}");
    assert_eq!(e.c.len, len);
    assert!(e.logits().iter().zip(&want).all(|(a, b)| a == b), "Backspace испортил логиты");
    assert_eq!(e.typed().collect::<String>(), "привет, как де");
    println!("«привет, как де» → {}", hint(&mut e));
    // 2. дописывание не трогает кеш; прерванное — тоже
    assert_eq!(e.c.len, len);
    let mut n = 0;
    let mut w = ['\0'; RESERVE];
    assert!(e.complete(&mut w, &mut || { n += 1; n > 1 }).is_none(), "прерывание не сработало");
    assert_eq!(e.c.len, len);
    assert!(e.logits().iter().zip(&want).all(|(a, b)| a == b));
    // 3. Заглавные, длинный текст с пересборкой контекста, Backspace за начало кеша
    e.feed(Ev::Reset);
    typ(&mut e, "Слушай, ты завтра сможешь подойти к трём часам или лучше перенесём на пятницу, как дума");
    let h = hint(&mut e);
    println!("после длинной фразы: {} пересборок, «…как дума» → {h}", e.rebuilds);
    assert!(e.c.len <= CTX - RESERVE + 1);
    for _ in 0..40 { e.feed(Ev::Backspace); }
    let t: String = e.typed().collect();
    println!("после 40 Backspace: «{t}», кеш {} позиций, пересборок {}", e.c.len, e.rebuilds);
    // сверка: кеш после всего этого = свежий расчёт последних букв
    let tail: String = t.chars().rev().take(e.c.len - 1).collect::<Vec<_>>().into_iter().rev().collect();
    let got = *e.logits();
    let (m2, _) = Model::load().unwrap();
    let mut fresh = Engine::new(m2, Direct);
    typ(&mut fresh, &tail);
    assert!(fresh.logits().iter().zip(&got).all(|(a, b)| (a - b).abs() < 1e-5), "пересобранный кеш не совпал со свежим");
    println!("кеш совпадает со свежим расчётом «{tail}»");
    println!("всё сходится");
}
