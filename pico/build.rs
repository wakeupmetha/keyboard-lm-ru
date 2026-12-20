use std::{env, fmt::Write, fs, path::PathBuf};

/// Таблица f на [lo, lo + 16] с шагом 1/256 (4097 узлов): считается здесь, на ПК, точно.
/// На RP2040 процедура float→int из ROM округляет отрицательные к -∞, и libm на чипе врёт.
fn table(name: &str, lo: f64, f: impl Fn(f64) -> f64) -> String {
    let mut s = format!("#[cfg_attr(target_os = \"none\", link_section = \".data.{name}\")]\npub static {name}: [f32; 4097] = [");
    for i in 0..=4096 {
        write!(s, "{:e},", f(lo + i as f64 / 256.0) as f32).unwrap();
    }
    s + "];\n"
}

fn erf(x: f64) -> f64 {
    // ряд Тейлора, на |x| ≤ 6 сходится до точности f64 с запасом
    let (mut sum, mut term, mut n) = (x, x, 0.0);
    while term.abs() > 1e-17 * sum.abs().max(1e-300) {
        n += 1.0;
        term *= -x * x / n;
        sum += term / (2.0 * n + 1.0);
    }
    sum * 2.0 / std::f64::consts::PI.sqrt()
}

fn main() {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    if fs::copy("memory.x", out.join("memory.x")).is_ok() {
        println!("cargo:rustc-link-search={}", out.display());
    }
    // Таблицы с шагом 1/256 для поиска без интерполяции, лежат в RAM (.data). Ошибка мельче шага int8.
    let gelu = table("GELU256", -8.0, |x| 0.5 * x * (1.0 + if x.abs() < 6.0 { erf(x / 2f64.sqrt()) } else { x.signum() }));
    let exp = table("EXP256", -16.0, f64::exp);
    fs::write(out.join("tables.rs"), gelu + &exp).unwrap();
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=memory.x");
    println!("cargo:rerun-if-changed=../model_small_long_int8.bin");
}
