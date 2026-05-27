"""Parsē Samba vfs_full_audit žurnālu uz notikumu žurnāla CSV (iter4: gap 5400 s)."""

import argparse
import csv
import lzma
import sys
from pathlib import Path

import pandas as pd

KEEP_OPS = {"openat", "close", "create_file", "renameat", "unlinkat", "mkdirat"}
SESSION_GAP_SECONDS_DEFAULT = 5400  # 1,5 h
MIN_EVENTS_PER_CASE_DEFAULT = 2


def open_log(path: Path):
    if path.suffix == ".xz":
        return lzma.open(path, mode="rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def parse_line(line: str):
    line = line.strip()
    if not line:
        return None
    parts = line.split("|")
    if len(parts) < 8:
        return None
    operation = parts[5].strip()
    if operation not in KEEP_OPS:
        return None
    result = parts[6].strip()
    norm_result = (
        "success" if result == "ok"
        else f"fail ({result})" if result
        else "fail"
    )
    return {
        "case_id":   parts[-1].strip(),
        "activity":  operation,
        "timestamp": parts[0].strip(),
        "user":      parts[1].strip(),
        "ip":        parts[2].strip(),
        "host":      parts[3].strip(),
        "share":     parts[4].strip(),
        "result":    norm_result,
    }


def parse_file(path: Path):
    events, errors = [], 0
    with open_log(path) as f:
        for line in f:
            try:
                e = parse_line(line)
                if e:
                    events.append(e)
            except Exception:
                errors += 1
    return events, errors


def collect_files(input_path: Path):
    if input_path.is_dir():
        return sorted(
            f for f in input_path.iterdir()
            if f.is_file() and (f.suffix in (".xz", "") or f.name.startswith("audit"))
        )
    return [input_path]


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip())
    ap.add_argument("input", type=Path, help="Žurnālfails vai direktorija")
    ap.add_argument("output", type=Path, help="Izvades CSV ceļš (piem: v2/iter4/event_log_example.csv)")
    ap.add_argument("--gap", type=int, default=SESSION_GAP_SECONDS_DEFAULT,
                    help=f"Sesijas slieksnis sekundēs (default: {SESSION_GAP_SECONDS_DEFAULT})")
    ap.add_argument("--min-events", type=int, default=MIN_EVENTS_PER_CASE_DEFAULT,
                    help=f"Atmest gadījumus zem N notikumiem (default: {MIN_EVENTS_PER_CASE_DEFAULT})")
    args = ap.parse_args()

    files = collect_files(args.input)
    print(f"Parsing {len(files)} file(s)...")

    all_events = []
    for f in files:
        print(f"  {f.name} ...", end=" ", flush=True)
        events, errors = parse_file(f)
        all_events.extend(events)
        err_str = f" ({errors} errors)" if errors else ""
        print(f"{len(events):,} events{err_str}")

    if not all_events:
        print("No events parsed, aborting.")
        sys.exit(1)

    df = pd.DataFrame(all_events)

    # vasaras/ziemas laika maiņas dēļ var būt nepareizi laika zīmogos, tāpēc parasti ir labāk atmest neparsējamos nekā mēģināt tos labot
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    pre = len(df)
    df = df.dropna(subset=["timestamp"])
    dropped = pre - len(df)
    if dropped:
        print(f"  Dropped {dropped} rows with unparseable timestamps")

    df["_order"] = range(len(df))
    df = df.sort_values(["case_id", "timestamp", "_order"]).reset_index(drop=True)

    # Sesijas sadalījums pēc gap sliekšņa: case_id = <ceļš>::S<n>
    gap = pd.Timedelta(seconds=args.gap)
    diff = df.groupby("case_id")["timestamp"].diff()
    new_session = diff.isna() | (diff > gap)
    df["session_num"] = new_session.groupby(df["case_id"]).cumsum().astype(int)
    df["case_id"] = df["case_id"] + "::S" + df["session_num"].astype(str)
    df = df.drop(columns=["session_num", "_order"])

    # Atmest singleton trasas
    case_sizes = df.groupby("case_id").size()
    keep_cases = case_sizes[case_sizes >= args.min_events].index
    pre = len(df)
    df = df[df["case_id"].isin(keep_cases)].reset_index(drop=True)
    print(f"  Dropped {pre - len(df):,} events from short cases "
          f"(< {args.min_events} events)")

    df = df.sort_values(["case_id", "timestamp"]).reset_index(drop=True)
    df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S.%f%z")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cols = ["case_id", "activity", "timestamp", "user", "ip", "host", "share", "result"]
    df[cols].to_csv(args.output, index=False, quoting=csv.QUOTE_MINIMAL)

    size_mb = args.output.stat().st_size / 1_048_576
    print(f"\nSaved {len(df):,} events across {df['case_id'].nunique():,} cases")
    print(f"  -> {args.output} ({size_mb:.1f} MB)")
    print(f"  Activity breakdown:")
    for act, n in df["activity"].value_counts().items():
        print(f"    {act:<14s} {n:>10,}")


if __name__ == "__main__":
    main()
