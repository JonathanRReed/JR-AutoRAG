"""Time the shelf reader on a folder of public samples. Run with the API environment on Linux.

PYTHONPATH=api api/.venv/bin/python scripts/profile-shelf-reader.py FOLDER
Two timed passes, then one separate cProfile pass. Times include Office helper CPU.
"""

import argparse
import cProfile
import hashlib
import json
import logging
import os
import pstats
import resource
import tempfile
import time
from collections import Counter
from pathlib import Path

import docx  # noqa: F401
import pptx  # noqa: F401
import pypdfium2  # noqa: F401
import python_calamine  # noqa: F401
from app.core import archive_safety, markdown_text, office_text, source_screening  # noqa: F401
from app.shelves import limits, reading


def cpu():
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + children.ru_utime + children.ru_stime


def measure(module, name, stage, times):
    original = getattr(module, name)

    def timed(*args, **kwargs):
        start = cpu()
        try:
            return original(*args, **kwargs)
        finally:
            times[stage] += cpu() - start

    setattr(module, name, timed)


def profile(paths, folder, times):
    directory = Path(folder)
    for turn in range(3):
        def one(job, turn=turn):
            profiler = cProfile.Profile() if turn == 2 else None
            if profiler:
                profiler.enable()
            start = cpu()
            data = reading._read_file(job)
            times["total"] = cpu() - start
            if profiler:
                profiler.disable()
                profiler.dump_stats(str(directory / job["index"]))
            return json.dumps(times).encode() + b"\n" + data

        reading._WORK["profile"] = one
        total, states = Counter(), Counter()
        digest = hashlib.sha256()
        for index, path in enumerate(paths):
            job = {"do": "profile", "type": path.suffix[1:].lower(), "name": path.name, "index": str(index),
                   "path": os.fsencode(path).hex(), "redact": True, "first": False}
            # Run the normal isolated child. Its reply has an extra line for this benchmark.
            raw = reading._one(job)
            meta, data = raw.split(b"\n", 1)
            total.update(json.loads(meta))
            digest.update(data)
            states[reading.unpack(data).about["state"]] += 1
        size = sum(p.stat().st_size for p in paths)
        if turn != 2:
            total["screen"] -= total["guard"]
            print(json.dumps({"round": turn, "bytes": size, "states": states, "sha256": digest.hexdigest(),
                              "cpu_per_gb": {k: round(v * 1e9 / size, 2) for k, v in total.items()}}), flush=True)
        else:
            stats = pstats.Stats()
            for index in range(len(paths)):
                stats.add(str(directory / str(index)))
            stats.strip_dirs().sort_stats("cumulative").print_stats(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--mb", type=int, default=32)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    reading.words("Grüße")
    times = Counter()
    measure(reading, "_open", "open", times)
    measure(reading, "_screened", "screen", times)
    measure(source_screening, "sanitize_at_ingest", "guard", times)
    measure(reading, "mask_texts", "mask", times)
    measure(reading, "words_of", "words", times)
    if not limits.without_network():
        raise RuntimeError("the reader needs network isolation")
    files = sorted(args.folder.resolve().rglob("*"))
    for label, kinds in (("pdf", {"pdf"}), ("office", {"doc", "ppt", "xls", "docx", "pptx", "xlsx"}), ("text", {"txt"})):
        paths, size = [], 0
        for path in files:
            if path.suffix[1:].lower() in kinds and path.is_file() and path.stat().st_size <= 8_000_000:
                paths.append(path)
                size += path.stat().st_size
                if size >= args.mb * 1_000_000:
                    break
        if paths:
            print(label, len(paths), flush=True)
            with tempfile.TemporaryDirectory() as folder:
                profile(paths, folder, times)


if __name__ == "__main__":
    main()
