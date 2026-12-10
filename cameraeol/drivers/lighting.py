"""Light controller: two states, target lighting and flat-field panel.

Machine-vision light controllers (constant-current, strobe) take short ASCII commands on RS-232 or TCP.
The command strings differ between vendors, so they live in the cell file, not in the code:

    [lighting]
    port = "COM4"                 # or "tcp://192.168.1.20:2000"
    target = ["CH1 ON 80", "CH2 OFF"]
    flat_field = ["CH1 OFF", "CH2 ON 60"]
    ack = "OK"                    # expected reply to each command, empty to skip
    settle_s = 0.05               # LED current and diffuser warm-up

A missing acknowledgement stops the unit: a view taken under the wrong light is worse than no view.
"""
from __future__ import annotations

import socket
import time

from ..hal import Lighting


class _Tcp:
    def __init__(self, host: str, port: int, timeout: float):
        self.s = socket.create_connection((host, port), timeout=timeout)
        self.s.settimeout(timeout)

    def write(self, b: bytes) -> None:
        self.s.sendall(b)

    def readline(self) -> bytes:
        out = b""
        while not out.endswith(b"\n"):
            c = self.s.recv(1)
            if not c:
                break
            out += c
        return out

    def close(self) -> None:
        self.s.close()


class CommandLighting(Lighting):
    def __init__(self, port: str, target: list[str], flat_field: list[str], ack: str = "", settle_s: float = 0.05,
                 eol: str = "\r\n", timeout_s: float = 1.0, link=None):
        if link is None:
            if port.startswith("tcp://"):
                host, p = port[6:].rsplit(":", 1)
                link = _Tcp(host, int(p), timeout_s)
            else:
                import serial
                link = serial.Serial(port, 115200, timeout=timeout_s)
        self.link, self.cmds = link, {"target": target, "flat": flat_field}
        self.ack, self.settle, self.eol = ack, settle_s, eol
        self.state = None

    def _send(self, which: str) -> None:
        for cmd in self.cmds[which]:
            self.link.write((cmd + self.eol).encode("ascii"))
            if self.ack:
                reply = self.link.readline().decode("ascii", "replace").strip()
                if self.ack not in reply:
                    raise RuntimeError(f"light controller: '{cmd}' answered '{reply}', expected '{self.ack}'")
        time.sleep(self.settle)
        self.state = which

    def target_mode(self) -> None:
        self._send("target")

    def flat_field_mode(self) -> None:
        self._send("flat")

    def close(self) -> None:
        self.link.close()


class FakeLink:
    """Records commands, answers OK (or a scripted failure)."""

    def __init__(self, fail_on: str | None = None):
        self.sent: list[str] = []
        self.fail_on = fail_on

    def write(self, b: bytes) -> None:
        self.sent.append(b.decode().strip())

    def readline(self) -> bytes:
        return b"ERR\r\n" if self.fail_on and self.sent and self.fail_on in self.sent[-1] else b"OK\r\n"

    def close(self) -> None:
        pass
