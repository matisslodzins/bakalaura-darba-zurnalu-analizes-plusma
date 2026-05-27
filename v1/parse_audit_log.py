"""Parsē Samba vfs_full_audit žurnālu uz notikumu žurnāla CSV."""

import sys
import csv
import lzma
from pathlib import Path

MEANINGFUL_OPS = {"openat", "create_file", "close", "renameat", "unlinkat"}


def open_log(path):
    path = Path(path)
    if path.suffix == ".xz":
        return lzma.open(path, mode="rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def parse_line(line):
    line = line.strip()
    if not line:
        return None

    parts = line.split("|")
    if len(parts) < 8:
        return None

    timestamp = parts[0].strip()
    user      = parts[1].strip()
    ip        = parts[2].strip()
    host      = parts[3].strip()
    share     = parts[4].strip()
    operation = parts[5].strip()
    result    = parts[6].strip()
    filepath  = parts[-1].strip()

    if operation not in MEANINGFUL_OPS:
        return None

    norm_result = "success" if result == "ok" else f"fail ({result})" if result else "fail"

    return {
        "case_id":   filepath,
        "activity":  operation,
        "timestamp": timestamp,
        "user":      user,
        "ip":        ip,
        "host":      host,
        "share":     share,
        "result":    norm_result,
    }


def parse_file(path):
    events = []
    errors = 0
    with open_log(path) as f:
        for line in f:
            try:
                event = parse_line(line)
                if event:
                    events.append(event)
            except Exception:
                errors += 1
    return events, errors


def main():
    if len(sys.argv) < 3:
        print("Usage: python parse_audit_log.py <input_file_or_dir> <output.csv>")
        sys.exit(1)

    input_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2])

    if input_path.is_dir():
        files = sorted([
            f for f in input_path.iterdir()
            if f.is_file() and (f.suffix in (".xz", "") or f.name.startswith("audit"))
        ])
    else:
        files = [input_path]

    print(f"Parsing {len(files)} file(s)...")

    all_events = []
    for f in files:
        print(f"  {f.name} ...", end=" ", flush=True)
        events, errors = parse_file(f)
        all_events.extend(events)
        err_str = f" ({errors} errors)" if errors else ""
        print(f"{len(events):,} events{err_str}")

    all_events.sort(key=lambda e: e["timestamp"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["case_id", "activity", "timestamp", "user", "ip", "host", "share", "result"]
    with open(output_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_events)

    size_mb = output_path.stat().st_size / 1_048_576
    print(f"\nSaved {len(all_events):,} events -> {output_path} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
