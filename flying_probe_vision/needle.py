"""Needle (Z) servo, driven through the rack.py command line in ~/servo_control.

Each move runs `rack.py move <mm> --delay 0`, the command already proven by hand.
There is no touch sensor yet: the three limits are servo positions taught by hand
(top of travel, needle on the PCB, needle on the base plate) and kept in a file.
"""
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

from head_centering import CenterError, require

RACK_DIR = Path(os.environ.get("RACK_DIR", "~/servo_control")).expanduser()
LIMITS_FILE = Path(__file__).parent / "run" / "needle_limits.json"
UP_SIGN = -1  # rack.py: a negative distance raises the needle
COUNTS_PER_MM = 4096 / (math.pi * 24)  # until a move reports its own ratio: 24 mm pinion, 4096 counts a turn
MAX_STEP_MM = 10.0
SEGMENT_MM = 19.0  # rack.py refuses a command over 20 mm; a longer travel is split, with a margin
AT_LIMIT_COUNTS = 2  # the servo settles within a count or two
RAISED_MM = 0.3  # this close to the top limit counts as raised for an XY move
FRESH_S = 15.0  # a position older than this is read again before it is trusted
TIMEOUT = 20.0
NAMES = {"top": "上限", "pcb": "PCB 面", "floor": "底板"}


class Needle:
    def __init__(self, directory=RACK_DIR, limits_file=LIMITS_FILE, run=subprocess.run):
        self.directory = Path(directory)
        self.limits_file = Path(limits_file)
        self.run = run
        self.lock = threading.Lock()
        self.position = None  # servo counts
        self.position_time = 0.0
        self.counts_per_mm = COUNTS_PER_MM
        self.limits = {name: None for name in NAMES}
        self.lower = "pcb"  # which limit stops a descent
        self.auto_raise = True  # raise the needle before every XY move; switch off while debugging
        try:
            data = json.loads(self.limits_file.read_text(encoding="utf-8"))
            self.limits = {name: data["limits"][name] if type(data["limits"][name]) is int else None for name in NAMES}
            self.lower = data["lower"] if data["lower"] in ("pcb", "floor") else "pcb"
            self.auto_raise = data.get("auto_raise") is not False  # a missing or odd value keeps the safe default
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass

    def state(self):
        stop = self._stop("down")
        known = stop is not None and self.position is not None
        return {"available": (self.directory / "rack.py").is_file(), "position": self.position,
                "limits": dict(self.limits), "lower": self.lower, "stop": stop, "auto_raise": self.auto_raise,
                "height_mm": self._depth(self.limits[stop]) - self._depth(self.position) if known else None}

    def _save(self, limits, lower, auto_raise):
        self.limits_file.parent.mkdir(parents=True, exist_ok=True)
        self.limits_file.write_text(json.dumps({"schema": 1, "limits": limits, "lower": lower, "auto_raise": auto_raise},
                                               indent=2), encoding="utf-8")

    def _rack(self, mm):
        require((self.directory / "rack.py").is_file(), f"找不到舵机脚本 {self.directory / 'rack.py'}", 503)
        python = self.directory / ".venv/bin/python"
        command = [str(python) if python.exists() else sys.executable, "rack.py", "move", f"{mm:.3f}", "--delay", "0"]
        try:
            done = self.run(command, cwd=self.directory, capture_output=True, text=True, timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            raise CenterError("舵机脚本超时，请检查舵机和接线", 503) from None
        except OSError as exc:
            raise CenterError(f"舵机脚本无法启动：{exc}", 503) from None
        lines = [line.strip() for line in (done.stdout + "\n" + done.stderr).splitlines() if line.strip()]
        return done, lines[-1] if lines else ""

    def _read(self):
        """Current servo position. rack.py prints it before every move, so a zero move reads it."""
        if self.position is not None and time.monotonic() - self.position_time < FRESH_S:
            return self.position
        done, last = self._rack(0)
        found = re.search(r"position=(-?\d+)", done.stdout)
        require(found, "读不到舵机位置：" + (last or f"退出码 {done.returncode}"), 503)
        self.position, self.position_time = int(found.group(1)), time.monotonic()
        return self.position

    def _depth(self, counts):
        """Millimetres below servo count zero; larger is lower whatever the servo's direction."""
        return -UP_SIGN * counts / self.counts_per_mm

    def _stop(self, direction):
        """The limit that ends a move in this direction, or None when it has not been taught."""
        if direction == "up":
            return "top" if self.limits["top"] is not None else None
        for name in (("pcb", "floor") if self.lower == "pcb" else ("floor",)):
            if self.limits[name] is not None:
                return name
        return None

    def _room(self, direction, stop):
        """Millimetres the needle can still travel in this direction before the limit."""
        return (self._depth(self.limits[stop]) - self._depth(self._read())) * (-1 if direction == "up" else 1)

    @staticmethod
    def _segments(mm):
        """Split a travel into pieces that rack.py will accept (it refuses over 20 mm per command).

        The pieces are equal and at most SEGMENT_MM. Rounding them down to a thousandth leaves a
        remainder of a few thousandths of a millimetre, less than one servo count; it goes into the
        last piece, which therefore stays far below rack.py's 20 mm, instead of costing a command."""
        count = max(1, math.ceil(round(mm, 6) / SEGMENT_MM))
        piece = math.floor(mm / count * 1000) / 1000
        pieces = [piece] * count
        pieces[-1] = round(mm - piece * (count - 1), 3)
        return pieces

    def _go(self, direction, mm):
        """Travel mm in one direction, in as many rack.py commands as it takes.

        Each command ends with a reading, so a failure part-way stops there and says how far it got."""
        sign = UP_SIGN if direction == "up" else -UP_SIGN
        pieces, last, done_mm = self._segments(mm), "", 0.0
        for index, piece in enumerate(pieces):
            done, last = self._rack(sign * piece)
            self.position = None
            if done.returncode != 0:
                where = f"（共 {len(pieces)} 段，第 {index + 1} 段失败，已走 {done_mm:.3f} / {mm:.3f} mm）" if len(pieces) > 1 else ""
                raise CenterError("舵机移动失败：" + (last or f"退出码 {done.returncode}") + where, 503)
            done_mm += piece
            reached = re.search(r"reached\s+(-?\d+)", done.stdout)
            if reached:
                self.position, self.position_time = int(reached.group(1)), time.monotonic()
            ratio = re.search(r"start=(-?\d+)\s+target=(-?\d+)\s+\(([-+]?[\d.]+)\s*mm", done.stdout)
            if ratio and abs(float(ratio.group(3))) >= 1:
                self.counts_per_mm = abs((int(ratio.group(2)) - int(ratio.group(1))) / float(ratio.group(3)))
        return last

    def move(self, direction, mm=None):
        """Jog by mm, shortened to end on a limit; without mm, travel all the way to the limit."""
        require(direction in ("up", "down"), "方向应为 up 或 down", 400)
        require(mm is None or 0 < mm <= MAX_STEP_MM, f"单次移动应大于 0 且不超过 {MAX_STEP_MM:g} mm", 400)
        require(self.lock.acquire(blocking=False), "针正在移动，请稍候")
        try:
            wanted, stop = mm, self._stop(direction)
            require(stop or mm is not None, "还没有设置这个方向的限位")
            if stop:
                room = self._room(direction, stop)
                require(room * self.counts_per_mm > AT_LIMIT_COUNTS, f"已到限位（{NAMES[stop]}）")
                mm = math.floor(room * 1000) / 1000 if mm is None else min(mm, math.floor(room * 1000) / 1000)
            last = self._go(direction, mm)
            return {"direction": direction, "mm": mm, "limit": stop if wanted is None or mm < wanted else None,
                    "position": self.position, "output": last}
        finally:
            self.lock.release()

    def clear(self):
        """Before an XY move: raise the needle to the top limit unless it is already there.

        Returns True when it had to move. With the switch off, without the servo script, or
        without a taught top limit there is nothing to check against, and the XY move goes ahead."""
        if not self.auto_raise or self.limits["top"] is None or not (self.directory / "rack.py").is_file():
            return False
        with self.lock:
            room = self._room("up", "top")
            if room <= RAISED_MM:
                return False
            self._go("up", math.floor(room * 1000) / 1000)
            require(self._room("up", "top") <= RAISED_MM, "针没有抬到上限，XY 不移动", 503)
            return True

    def configure(self, change):
        """Teach one limit at the current position, choose the descent limit, forget all three,
        or switch the automatic raise before XY moves on or off."""
        require(self.lock.acquire(blocking=False), "针正在移动，请稍候")
        try:
            limits, lower, auto_raise = dict(self.limits), self.lower, self.auto_raise
            if "auto_raise" in change:
                require(type(change["auto_raise"]) is bool, "请求参数无效", 400)
                auto_raise = change["auto_raise"]
            elif change.get("clear") is True:
                limits = {name: None for name in NAMES}
            elif change.get("set") in NAMES:
                self.position = None  # always measured now, never remembered
                limits[change["set"]] = self._read()
                if change["set"] == "pcb":
                    lower = "pcb"
                order = [self._depth(limits[name]) for name in ("top", "pcb", "floor") if limits[name] is not None]
                require(order == sorted(order) and (limits["top"] is None or order.count(order[0]) == 1),
                        "顺序不对：上限要高于 PCB 面，PCB 面不能低于底板")
            elif change.get("lower") in ("pcb", "floor"):
                lower = change["lower"]
            else:
                raise CenterError("请求参数无效", 400)
            self._save(limits, lower, auto_raise)
            self.limits, self.lower, self.auto_raise = limits, lower, auto_raise
            return self.state()
        finally:
            self.lock.release()
