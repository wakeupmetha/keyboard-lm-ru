#!/bin/sh
# Сборка прошивки в target/keyboard-lm-pico.uf2 (нужны: rustup target add thumbv6m-none-eabi; rustup component add llvm-tools).
set -e
cd "$(dirname "$0")"
cargo build --release
OBJCOPY=$(ls ~/.rustup/toolchains/*/lib/rustlib/*/bin/llvm-objcopy* | head -1)
"$OBJCOPY" -O binary target/thumbv6m-none-eabi/release/keyboard-lm-pico target/fw.bin
python uf2.py target/fw.bin target/keyboard-lm-pico.uf2
