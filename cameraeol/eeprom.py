"""Calibration storage in the module's own EEPROM.

A navigation camera must carry its calibration: the module is swapped between airframes, the flight
computer is reflashed, a file next to the station is lost. A 24C64-class I2C EEPROM (8 KiB, 32-byte pages,
~5 ms write cycle) on the module board is the usual place.

Layout (little endian), written once at the end of line:

    offset  size  field
    0       4     magic  b"CEOL"
    4       2     layout version (1)
    6       2     flags (bit 0: compressed)
    8       4     payload length in bytes
    12      4     CRC-32 of the payload (zlib.crc32)
    16      16    first 16 bytes of the payload's SHA-256 (ties the EEPROM to the certificate)
    32      n     payload: the station's canonical calibration JSON, zlib-compressed

Writing: page by page, waiting for the write cycle, then reading the whole image back and comparing
byte for byte. Reading: magic, version, length bounds, CRC and hash are all checked; a module whose
EEPROM does not verify is treated as uncalibrated, never as "probably fine".

The bus is anything with read(addr, n) -> bytes and write(addr, data): smbus2 on the companion
computer (I2CBus below), a USB-I2C adapter on the station PC, or FakeEeprom in tests.
"""
from __future__ import annotations

import hashlib
import struct
import time
import zlib

MAGIC = b"CEOL"
LAYOUT = 1
HEADER = struct.Struct("<4sHHII16s")
assert HEADER.size == 32


class EepromError(RuntimeError):
    pass


def pack(blob: bytes, capacity: int = 8192) -> bytes:
    payload = zlib.compress(blob, 9)
    img = HEADER.pack(MAGIC, LAYOUT, 1, len(payload), zlib.crc32(payload) & 0xFFFFFFFF,
                      hashlib.sha256(blob).digest()[:16]) + payload
    if len(img) > capacity:
        raise EepromError(f"calibration image {len(img)} B does not fit in {capacity} B")
    return img


def unpack(img: bytes) -> bytes:
    if len(img) < HEADER.size:
        raise EepromError("image shorter than its header")
    magic, layout, flags, n, crc, h16 = HEADER.unpack_from(img)
    if magic != MAGIC:
        raise EepromError("blank or foreign EEPROM (no CEOL magic)")
    if layout != LAYOUT:
        raise EepromError(f"layout {layout} not supported by this software")
    if n > len(img) - HEADER.size:
        raise EepromError("payload length exceeds the EEPROM")
    payload = img[HEADER.size:HEADER.size + n]
    if zlib.crc32(payload) & 0xFFFFFFFF != crc:
        raise EepromError("CRC mismatch: corrupted calibration")
    blob = zlib.decompress(payload) if flags & 1 else payload
    if hashlib.sha256(blob).digest()[:16] != h16:
        raise EepromError("hash mismatch: payload does not match its certificate")
    return blob


class CalibrationEeprom:
    """write_calibration / read_calibration for a CameraDevice, on a 24Cxx-class EEPROM."""

    def __init__(self, bus, capacity: int = 8192, page: int = 32, write_cycle_s: float = 0.005):
        self.bus, self.capacity, self.page, self.tw = bus, capacity, page, write_cycle_s

    def write(self, blob: bytes) -> None:
        img = pack(blob, self.capacity) if blob else b"\xff" * HEADER.size   # empty blob = erase header
        for a in range(0, len(img), self.page):
            self.bus.write(a, img[a:a + self.page])
            time.sleep(self.tw)
        back = self.bus.read(0, len(img))
        if back != img:
            bad = next(i for i, (x, y) in enumerate(zip(back, img)) if x != y)
            raise EepromError(f"read-back differs at byte {bad}: EEPROM write-protected or failing")

    def read(self) -> bytes:
        head = self.bus.read(0, HEADER.size)
        if head[:4] != MAGIC:
            return b""
        n = HEADER.unpack(head)[3]
        return unpack(head + self.bus.read(HEADER.size, min(n, self.capacity - HEADER.size)))


class I2CBus:
    """24Cxx on Linux i2c-dev through smbus2 (pip install smbus2): 16-bit memory address, page writes."""

    def __init__(self, bus: int = 1, address: int = 0x50):
        from smbus2 import SMBus, i2c_msg
        self._msg = i2c_msg
        self.dev, self.addr = SMBus(bus), address

    def write(self, mem: int, data: bytes) -> None:
        self.dev.i2c_rdwr(self._msg.write(self.addr, [mem >> 8, mem & 0xFF, *data]))

    def read(self, mem: int, n: int) -> bytes:
        out = b""
        while n > 0:
            k = min(n, 256)
            w, r = self._msg.write(self.addr, [mem >> 8, mem & 0xFF]), self._msg.read(self.addr, k)
            self.dev.i2c_rdwr(w, r)
            out += bytes(r)
            mem, n = mem + k, n - k
        return out


class FakeEeprom:
    """24C64 in memory, with page-boundary wrap-around (a classic driver bug) and optional write protect."""

    def __init__(self, capacity: int = 8192, page: int = 32, write_protect: bool = False):
        self.mem = bytearray(b"\xff" * capacity)
        self.page, self.wp = page, write_protect

    def write(self, mem: int, data: bytes) -> None:
        if self.wp:
            return
        base = mem - mem % self.page
        for i, b in enumerate(data):
            self.mem[base + (mem - base + i) % self.page] = b

    def read(self, mem: int, n: int) -> bytes:
        return bytes(self.mem[mem:mem + n])
