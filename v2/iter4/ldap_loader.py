"""LDAP grupu/lietotāju kartējuma ielāde priekš analise_v2_iter4.py."""
from __future__ import annotations

import csv
import logging
import sys
from collections import defaultdict
from pathlib import Path

log = logging.getLogger(__name__)

_DEFAULT_CSV = Path(__file__).parent / "ldap_grupas_un_lietotaji_example.csv"


def load_ldap(
    path: Path | str | None = None,
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    if path is None:
        path = _DEFAULT_CSV
    path = Path(path)

    group_to_users: dict[str, set[str]] = defaultdict(set)
    user_to_groups: dict[str, set[str]] = defaultdict(set)

    if not path.exists():
        log.warning(
            "LDAP CSV nav atrasts: %s — globālā bāze tiek lietota visiem lietotājiem",
            path,
        )
        return {}, {}

    try:
        with open(path, newline="", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            next(reader)  # izlaist galvenes rindu
            for row in reader:
                if len(row) < 3:
                    continue
                group = row[1].strip()
                uid_field = row[2].strip()
                if not group or not uid_field.startswith("uid="):
                    continue
                username = uid_field[4:]  # nost "uid=" prefiksu
                if not username:
                    continue
                group_to_users[group].add(username)
                user_to_groups[username].add(group)
    except Exception as exc:
        log.warning(
            "LDAP CSV nolasīšanas kļūda: %s — globālā bāze tiek lietota visiem lietotājiem",
            exc,
        )
        return {}, {}

    g2u = dict(group_to_users)
    u2g = dict(user_to_groups)
    log.info("LDAP: %d grupas, %d lietotāji (no %s)", len(g2u), len(u2g), path)
    return g2u, u2g


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    g2u, u2g = load_ldap(csv_path)
    print(f"Grupas : {len(g2u)}")
    print(f"Lietotāji: {len(u2g)}")
    print()
    top5 = sorted(u2g.items(), key=lambda kv: -len(kv[1]))[:5]
    print("Top-5 lietotāji pēc grupas dalībnieku skaita:")
    for user, groups in top5:
        print(f"  {user}: {len(groups)} grupas")
