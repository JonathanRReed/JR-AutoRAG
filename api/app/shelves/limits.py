"""Limits for a process that reads files from outside: no network, and a cap on memory and time."""

from __future__ import annotations

import ctypes
import os
import platform
import resource
import signal
import struct
import sys
import threading
import time

_NO_NEW_PRIVS, _SECCOMP, _PARENT_DIED, _FILTER_MODE = 38, 22, 1, 2
# The numbers of socket, socketpair and io_uring_setup, and the name of the machine for the kernel.
_CALLS = {"x86_64": (0xC000003E, (41, 53, 425)), "aarch64": (0xC00000B7, (198, 199, 425))}


def without_network() -> bool:
    """This process and all that it starts can open no connection from here on. False when the system has no way to do that."""
    if sys.platform == "darwin":
        error = ctypes.c_char_p()
        return ctypes.CDLL("/usr/lib/libSystem.dylib").sandbox_init(b"(version 1)(allow default)(deny network*)", 0, ctypes.byref(error)) == 0
    if not sys.platform.startswith("linux") or platform.machine() not in _CALLS:
        return False
    machine, calls = _CALLS[platform.machine()]
    # Load the machine, stop at another one. Load the number of the call, refuse those above and the second set of numbers.
    steps = [(0x20, 0, 0, 4), (0x15, 1, 0, machine), (0x06, 0, 0, 0x80000000), (0x20, 0, 0, 0)]
    steps += [(0x35, 0, 1, 0x40000000), (0x06, 0, 0, 0x00050001)] if machine == 0xC000003E else []
    for call in calls:
        steps += [(0x15, 0, 1, call), (0x06, 0, 0, 0x00050001)]
    steps.append((0x06, 0, 0, 0x7FFF0000))
    program = ctypes.create_string_buffer(b"".join(struct.pack("HBBI", *step) for step in steps))

    class Program(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ushort), ("steps", ctypes.c_void_p)]

    system = ctypes.CDLL(None, use_errno=True)
    asked = Program(len(steps), ctypes.addressof(program))
    return (system.prctl(_NO_NEW_PRIVS, 1, 0, 0, 0) == 0
            and system.prctl(_SECCOMP, _FILTER_MODE, ctypes.byref(asked), 0, 0) == 0)


def end_with_parent() -> None:
    if sys.platform.startswith("linux"):
        ctypes.CDLL(None).prctl(_PARENT_DIED, signal.SIGKILL, 0, 0, 0)


OUT_OF_MEMORY = 77


def cap(memory: int, seconds: int) -> None:
    """End this process when it needs more memory or processor time than this."""
    resource.setrlimit(resource.RLIMIT_CPU, (seconds, seconds + 1))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if sys.platform.startswith("linux"):
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
        return
    unit = 1 if sys.platform == "darwin" else 1024  # A Mac has no such limit, so the process looks at itself.

    def watch() -> None:
        while resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit < memory:
            time.sleep(0.02)
        os._exit(OUT_OF_MEMORY)

    threading.Thread(target=watch, daemon=True).start()
