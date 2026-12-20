"""Плоский образ прошивки (.bin с адреса 0x10000000) -> .uf2 для диска RPI-RP2."""
import struct
import sys

data = open(sys.argv[1], "rb").read()
blocks = [data[i:i + 256] for i in range(0, len(data), 256)]
out = bytearray()
for n, b in enumerate(blocks):
    out += struct.pack("<8I", 0x0A324655, 0x9E5D5157, 0x2000, 0x10000000 + 256 * n, 256, n, len(blocks), 0xE48BFF56)
    out += b.ljust(476, b"\0") + struct.pack("<I", 0x0AB16F30)
open(sys.argv[2], "wb").write(out)
print(f"{sys.argv[2]}: {len(blocks)} блоков, {len(data) // 1024} КБ")
