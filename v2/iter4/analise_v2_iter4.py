"""Procesu izraces anomāliju noteikšana Samba audita žurnālos (v2, iter4)."""

from __future__ import annotations

import argparse as _argparse
import html
import json
import math
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

import pm4py
from pm4py.objects.conversion.log import converter as log_converter

try:
    from sklearn.cluster import DBSCAN
    from sklearn.preprocessing import StandardScaler
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

import logging as _logging
_logging.basicConfig(level=_logging.INFO, format="%(levelname)s %(message)s")

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


# Noklusējuma faili
_DEFAULT_EVENT_LOG = Path(__file__).parent / "event_log_example.csv"
_DEFAULT_LDAP_CSV = Path(__file__).parent / "ldap_grupas_un_lietotaji_example.csv"

# Argumentu apstrāde (pozicionālie + --ldap-csv)
_ap = _argparse.ArgumentParser(add_help=False)
_ap.add_argument("pos_args", nargs="*")
_ap.add_argument("--ldap-csv", dest="ldap_csv", default=str(_DEFAULT_LDAP_CSV))
_ap.add_argument("--no-peer-group", dest="no_peer_group", action="store_true",
                 help="Atspējo lomu grupas bāzlīniju (M5/M9/M10) — globālā bāze visiem")
_ap.add_argument("--no-exclusion", dest="no_exclusion", action="store_true",
                 help="Atspējo EXCLUDED_USERS izslēgšanu pirms detektoriem")
_parsed, _ = _ap.parse_known_args()
_pos = _parsed.pos_args

CSV_FILE   = Path(_pos[0]) if _pos else _DEFAULT_EVENT_LOG
OUTPUT_DIR = Path(_pos[1]) if len(_pos) > 1 else Path(__file__).parent / "results"
LDAP_CSV_PATH = Path(_parsed.ldap_csv)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Konfigurācija un sliekšņi
TOKEN_FITNESS_THRESHOLD    = 0.80
ALIGNMENT_FITNESS_THRESHOLD = 0.80
LOG_SKELETON_NOISE         = 0.00
LOG_SKELETON_MAX_DEV       = 0

DFG_USER_MIN_CASES         = 5
DFG_JACCARD_THRESHOLD      = 0.35

CLUSTER_EPS                = 0.75
CLUSTER_MIN_SAMPLES        = 5

BIGRAM_BOTTOM_PERCENTILE   = 0.01

VARIANT_LONG_TAIL_QUANTILE = 0.05
VARIANT_MIN_COUNT          = 1

DURATION_UPPER_QUANTILE    = 0.99
DURATION_LOWER_QUANTILE    = 0.01

DRIFT_BUCKET               = "1D"
DRIFT_JACCARD_THRESHOLD    = 0.30

HANDOVER_MIN_USERS         = 3
HANDOVER_EDGE_QUANTILE     = 0.05

# multi-evidence riska sliekšņi
import os as _os_iter2
USER_RISK_MIN_SCORE   = int(_os_iter2.environ.get("USER_RISK_MIN_SCORE", "15"))
USER_RISK_MIN_METHODS = int(_os_iter2.environ.get("USER_RISK_MIN_METHODS", "2"))

# M4 footprint outlier slieksnis
import os as _os
M4_OUTLIER_METHOD     = _os.environ.get("M4_OUTLIER_METHOD", "percentile")
M4_TOP_PERCENTILE     = float(_os.environ.get("M4_TOP_PERCENTILE", "0.05"))
M4_IQR_MULTIPLIER     = float(_os.environ.get("M4_IQR_MULTIPLIER", "1.5"))

EXCLUDED_USERS_DEFAULT = set()
ITER4_SKIP_EXCLUSIONS = (
    _os.environ.get("ITER4_SKIP_EXCLUSIONS", "0") == "1" or _parsed.no_exclusion
)
if ITER4_SKIP_EXCLUSIONS:
    EXCLUDED_USERS: set[str] = set()
    print("   (ITER4_SKIP_EXCLUSIONS=1: izslēgšana atspējota)")
else:
    EXCLUDED_USERS = EXCLUDED_USERS_DEFAULT

# lomu grupas bāzlīnijas parametri: grupa der, ja LDAP_members>=LDAP_MIN_MEMBERS un aktīvie>=PEER_MIN_ACTIVE
LDAP_MIN_MEMBERS = int(_os.environ.get("LDAP_MIN_MEMBERS", "6"))
PEER_MIN_ACTIVE  = int(_os.environ.get("PEER_MIN_ACTIVE", "5"))
PEER_MIN_EVENTS  = int(_os.environ.get("PEER_MIN_EVENTS", "50"))
ITER4_SKIP_PEER  = (
    _os.environ.get("ITER4_SKIP_PEER", "0") == "1" or _parsed.no_peer_group
)
if ITER4_SKIP_PEER:
    print("   (ITER4_SKIP_PEER=1: lomu grupas atspējotas — globālā bāzlīnija)")

SEVERITY = {
    "m1_token_replay":       "HIGH",
    "m2_alignment":          "HIGH",
    "m3_log_skeleton":       "HIGH",
    "m4_footprint":          "MEDIUM",
    "m5_dfg_divergence":     "MEDIUM",
    "m7_trace_cluster":      "MEDIUM",
    "m8_markov_bigram":      "MEDIUM",
    "m9_variant_long_tail":  "LOW",
    "m10_case_duration":     "LOW",
    "m11_concept_drift":     "MEDIUM",
    "m12_handover":          "MEDIUM",
}

METHOD_LABELS_LV = {
    "m1_token_replay":       "Atbilstība (token replay)",
    "m2_alignment":          "Atbilstība (izlīdzināšana)",
    "m3_log_skeleton":       "Deklaratīvais skelets",
    "m4_footprint":          "Footprint-matricas novirze",
    "m5_dfg_divergence":     "DFG novirze (lietotājs vs. lomu/globāls)",
    "m7_trace_cluster":      "Klasterizācijas izslīdējs",
    "m8_markov_bigram":      "Markova bigramu varbūtība",
    "m9_variant_long_tail":  "Variāciju garā aste (lomu/globāls)",
    "m10_case_duration":     "Ilguma izslīdējs (lomu/globāls)",
    "m11_concept_drift":     "Koncepcijas dreifs",
    "m12_handover":          "Darba nodošanas (SNA)",
}


def sev_rank(sev: str) -> int:
    return {"HIGH": 3, "MEDIUM": 2, "LOW": 1}.get(sev, 0)


# Notikumu žurnāla ielāde un izslēgto lietotāju filtrs
print("Lādējam notikumu žurnālu...")
df = pd.read_csv(CSV_FILE)

rename_map = {"case_id": "case:concept:name", "activity": "concept:name"}
if "timestamp" in df.columns:
    rename_map["timestamp"] = "time:timestamp"
elif "start_timestamp" in df.columns:
    rename_map["start_timestamp"] = "time:timestamp"
df = df.rename(columns=rename_map)
df["time:timestamp"] = pd.to_datetime(df["time:timestamp"], utc=True, errors="coerce")
df = df.dropna(subset=["time:timestamp"]).reset_index(drop=True)

_events_before_excl = len(df)

# noņem syslog atkārtojumu artifaktus ("message repeated N times: [ ...")
if "user" in df.columns:
    _artifact_mask = df["user"].str.startswith("message repeated ", na=False)
    _artifact_count = int(_artifact_mask.sum())
    if _artifact_count > 0:
        print(f"   Filtrēti {_artifact_count:,} syslog atkārtojumu artifakti "
              f"('message repeated ...')")
        df = df[~_artifact_mask].reset_index(drop=True)

# izslēdz sysadmin un servisa kontus
if EXCLUDED_USERS and "user" in df.columns:
    _excl_mask = df["user"].isin(EXCLUDED_USERS)
    _excl_count = int(_excl_mask.sum())
    _excl_pct = _excl_count / max(1, len(df)) * 100
    if _excl_pct > 5.0:
        print(f"   !! BRĪDINĀJUMS: izslēgšana noņem {_excl_pct:.1f}% notikumu "
              f"(>{5}% slieksnis) — pārbaudiet EXCLUDED_USERS")
    df = df[~_excl_mask].reset_index(drop=True)
    print(f"   Izslēgti {_excl_count:,} notikumi no {sorted(EXCLUDED_USERS)} "
          f"({_excl_pct:.2f}%)")
else:
    _excl_count = 0

# stabila kārtošana ar oriģinālrindas kārtu
df["_order"] = range(len(df))
df = df.sort_values(["case:concept:name", "time:timestamp", "_order"]).reset_index(drop=True)
df = df.drop(columns=["_order"])

print(f"   {len(df):,} notikumi | {df['case:concept:name'].nunique():,} gadījumi | "
      f"{df['concept:name'].nunique()} aktivitāšu tipi | "
      f"{df['user'].nunique() if 'user' in df.columns else '?'} lietotāji")


# PM4Py pārveide un globālā izrace
print("\nPārveidojam PM4Py formātā un veicam globālo izraci...")
formatted = pm4py.format_dataframe(
    df, case_id="case:concept:name",
    activity_key="concept:name",
    timestamp_key="time:timestamp",
)
pm4py_log = log_converter.apply(formatted)
print(f"   {len(pm4py_log):,} trases")

net, im, fm = pm4py.discover_petri_net_inductive(formatted)
print("   Izrakts Petri tīkls (Inductive Miner)")

global_dfg, global_sa, global_ea = pm4py.discover_dfg(formatted)
global_edges = set(global_dfg.keys())
print(f"   Globāls DFG: {len(global_edges)} šķautnes")

def trace_activities(trace) -> tuple:
    return tuple(e["concept:name"] for e in trace)

case_user = (df.groupby("case:concept:name")["user"].first()
             if "user" in df.columns else None)


# Lomu grupas sagatavošana
try:
    from ldap_loader import load_ldap as _load_ldap
    _group_to_users, _user_to_groups = _load_ldap(LDAP_CSV_PATH)
except Exception as _ldap_exc:
    print(f"   !! LDAP ielādes kļūda: {_ldap_exc} — globālā bāzlīnija visiem")
    _group_to_users, _user_to_groups = {}, {}

if ITER4_SKIP_PEER:
    _group_to_users, _user_to_groups = {}, {}

# katru lietotāju kartē uz primāro kvalificēto LDAP grupu; atkāpjas uz None (globāls)
class _PeerGroupIndex:
    def __init__(self, df, g2u, u2g):
        self.g2u = g2u  # grupa -> lietotājvārdu kopa (LDAP)
        self.u2g = u2g  # lietotājvārds -> grupu kopa (LDAP)
        if "user" in df.columns:
            self.user_event_counts = df["user"].value_counts()
        else:
            self.user_event_counts = pd.Series(dtype=int)
        self.active_users = set(
            self.user_event_counts[self.user_event_counts >= PEER_MIN_EVENTS].index
        )
        self._cache: dict[str, tuple[str | None, str | None]] = {}

    def primary_group(self, user: str) -> tuple[str | None, str | None]:
        if user in self._cache:
            return self._cache[user]

        groups = self.u2g.get(user, set())
        if not groups:
            result = (None, "lietotājs nav nevienā LDAP grupā")
            self._cache[user] = result
            return result

        best_group: str | None = None
        best_events = -1
        best_ldap_count = -1

        for g in groups:
            members = self.g2u.get(g, set())
            ldap_count = len(members)
            active_count = len(members & self.active_users)
            if ldap_count < LDAP_MIN_MEMBERS or active_count < PEER_MIN_ACTIVE:
                continue
            group_events = int(
                self.user_event_counts.reindex(list(members), fill_value=0).sum()
            )
            if group_events > best_events or (
                group_events == best_events and ldap_count > best_ldap_count
            ):
                best_events = group_events
                best_ldap_count = ldap_count
                best_group = g

        if best_group is None:
            qual_ldap = [g for g in groups if len(self.g2u.get(g, set())) >= LDAP_MIN_MEMBERS]
            if not qual_ldap:
                reason = (f"neviena no {len(groups)} grupām nav pietiekami liela "
                          f"(>={LDAP_MIN_MEMBERS} LDAP dalībnieki)")
            else:
                reason = (f"neviena kvalificētā grupā nav pietiekami daudz aktīvo "
                          f"({PEER_MIN_ACTIVE}+ ar >={PEER_MIN_EVENTS} notikumiem)")
            result = (None, reason)
        else:
            result = (best_group, None)

        self._cache[user] = result
        return result

    def peer_users(self, user: str) -> set[str]:
        group, _ = self.primary_group(user)
        if group is None:
            return set()
        return self.g2u.get(group, set()) - {user}


_peer_idx = _PeerGroupIndex(df, _group_to_users, _user_to_groups)

_peer_group_map: dict[str, dict] = {}
if "user" in df.columns:
    for _u in sorted(df["user"].unique()):
        _g, _reason = _peer_idx.primary_group(_u)
        _peer_group_map[_u] = {
            "primary_group": _g,
            "peer_baseline_used": _g is not None,
            "fallback_reason": _reason,
        }
        if _g is None:
            print(f"   Lomu fallback: {_u} → globāls ({_reason})")
        else:
            _active_peers = len(_peer_idx.peer_users(_u) & _peer_idx.active_users)
            print(f"   Lomu grupa: {_u} → {_g} "
                  f"({len(_peer_idx.g2u.get(_g, set()))} LDAP, "
                  f"{_active_peers} aktīvi)")


# Anomāliju noteikšanas metodes
anomaly_rows: list[dict] = []


def record(case, method, score, detail, user=None):
    if user is None and case_user is not None and case in case_user.index:
        user = case_user.loc[case]
    anomaly_rows.append({
        "case":     str(case) if case is not None else "",
        "user":     str(user) if user is not None else "",
        "method":   method,
        "severity": SEVERITY[method],
        "score":    float(score) if score is not None else 0.0,
        "detail":   str(detail),
    })


# M1 token replay
import os as _os_m1
M1_SKIP = _os_m1.environ.get("M1_SKIP", "0") == "1"
print("\nM1  Token replay atbilstība...")
if M1_SKIP:
    print("   izlaists (M1_SKIP=1)")
    tr_diag = []
try:
    if M1_SKIP:
        raise RuntimeError("skipped")
    tr_diag = pm4py.conformance_diagnostics_token_based_replay(formatted, net, im, fm)
    n_flag = 0
    for trace, diag in zip(pm4py_log, tr_diag):
        fit = diag.get("trace_fitness", 1.0)
        if fit < TOKEN_FITNESS_THRESHOLD:
            case = trace.attributes["concept:name"]
            record(case, "m1_token_replay", 1 - fit,
                   f"fitness={fit:.3f}, missing={diag.get('missing_tokens', 0)}")
            n_flag += 1
    print(f"   Atzīmēts: {n_flag} trases ar fitness < {TOKEN_FITNESS_THRESHOLD}")
except Exception as e:
    if str(e) == "skipped":
        pass
    else:
        print(f"   !! kļūda: {e}")


# M2 alignment
import gc as _gc
from pm4py.objects.log.obj import EventLog
ALIGNMENT_TOP_VARIANTS = int(_os.environ.get("M2_TOP_VARIANTS", "50"))
ALIGNMENT_MAX_VARIANT_LEN = int(_os.environ.get("M2_MAX_VARIANT_LEN", "200"))
SKIP_ALIGNMENTS = _os.environ.get("M2_SKIP", "0") == "1"
if SKIP_ALIGNMENTS:
    print("\nM2  Izlīdzināšanas (alignment) — izlaists (M2_SKIP=1)")
    al_diag = []
else:
    print(f"\nM2  Izlīdzināšanas (alignment) atbilstība "
          f"(top-{ALIGNMENT_TOP_VARIANTS} variantu, max garums "
          f"{ALIGNMENT_MAX_VARIANT_LEN})...")
try:
    if SKIP_ALIGNMENTS:
        raise RuntimeError("skipped")
    variant_to_traces: dict[tuple, list] = {}
    for tr in pm4py_log:
        v = tuple(e["concept:name"] for e in tr)
        variant_to_traces.setdefault(v, []).append(tr)
    short_enough = {v: ts for v, ts in variant_to_traces.items()
                    if len(v) <= ALIGNMENT_MAX_VARIANT_LEN}
    skipped_long = len(variant_to_traces) - len(short_enough)
    if skipped_long:
        print(f"   Izlaists {skipped_long} garu variantu "
              f"(>{ALIGNMENT_MAX_VARIANT_LEN} notikumi)")
    top_variants = sorted(short_enough.items(),
                          key=lambda kv: -len(kv[1]))[:ALIGNMENT_TOP_VARIANTS]
    sample_log = EventLog([traces[0] for _, traces in top_variants])
    print(f"   Aprēkināt izlīdzināšanu {len(sample_log)} variantiem "
          f"(sedz {sum(len(t) for _, t in top_variants):,} trases)")
    al_diag = pm4py.conformance_diagnostics_alignments(sample_log, net, im, fm)
    variant_fit = {v: (d.get("fitness", 1.0), d.get("cost", 0))
                   for (v, _), d in zip(top_variants, al_diag)}
    del al_diag, sample_log
    _gc.collect()
    n_flag = 0
    for v, traces in top_variants:
        fit, cost = variant_fit[v]
        if fit < ALIGNMENT_FITNESS_THRESHOLD:
            for tr in traces:
                case = tr.attributes["concept:name"]
                record(case, "m2_alignment", 1 - fit,
                       f"fitness={fit:.3f}, cost={cost}")
                n_flag += 1
    print(f"   Atzīmēts: {n_flag} trases ar alignment fitness "
          f"< {ALIGNMENT_FITNESS_THRESHOLD}")
except Exception as e:
    if str(e) == "skipped":
        print("   (M2 izlaists)")
    else:
        print(f"   !! kļūda (alignment can be slow): {e}")


# M3 log-skelets
M3_SKIP = _os.environ.get("M3_SKIP", "0") == "1"
print("\nM3  Log-skelets (deklaratīvās atbilstības)...")
if M3_SKIP:
    print("   izlaists (M3_SKIP=1)")
else:
    try:
        skeleton = pm4py.discover_log_skeleton(formatted, noise_threshold=LOG_SKELETON_NOISE)
        sk_diag = pm4py.conformance_log_skeleton(formatted, skeleton)
        n_flag = 0
        for trace, diag in zip(pm4py_log, sk_diag):
            devs = diag.get("deviations", []) if isinstance(diag, dict) else []
            if len(devs) > LOG_SKELETON_MAX_DEV:
                case = trace.attributes["concept:name"]
                record(case, "m3_log_skeleton", len(devs),
                       f"{len(devs)} violations, e.g. {devs[0] if devs else ''}")
                n_flag += 1
        print(f"   Atzīmēts: {n_flag} trases ar skelet-pārkāpumiem")
    except Exception as e:
        print(f"   !! kļūda: {e}")


# M4 footprint
print("\nM4  Footprint-matricas novirze...")
try:
    footprints = pm4py.discover_footprints(formatted)
    if isinstance(footprints, list):
        global_fp = None
        trace_fps = footprints
    else:
        global_fp = footprints
        trace_fps = pm4py.discover_footprints(pm4py_log)
        if not isinstance(trace_fps, list):
            trace_fps = [trace_fps] * len(pm4py_log)
    if global_fp is None:
        global_df = {"sequence": set(), "parallel": set()}
        for fp in trace_fps:
            global_df["sequence"].update(fp.get("sequence", set()))
            global_df["parallel"].update(fp.get("parallel", set()))
        global_fp = global_df
    unseen_counts = []
    trace_unseen_data = []
    for trace, fp in zip(pm4py_log, trace_fps):
        seq = fp.get("sequence", set())
        par = fp.get("parallel", set())
        unseen = (seq - global_fp.get("sequence", set())) | (par - global_fp.get("parallel", set()))
        uc = len(unseen)
        unseen_counts.append(uc)
        trace_unseen_data.append((trace, unseen))

    unseen_arr = np.array(unseen_counts) if unseen_counts else np.array([0])
    if M4_OUTLIER_METHOD == "binary":
        threshold = 0.0
    elif M4_OUTLIER_METHOD == "percentile":
        threshold = float(np.quantile(unseen_arr, 1 - M4_TOP_PERCENTILE))
    elif M4_OUTLIER_METHOD == "iqr":
        q1, q3 = np.quantile(unseen_arr, [0.25, 0.75])
        threshold = float(q3 + M4_IQR_MULTIPLIER * (q3 - q1))
    else:
        raise ValueError(f"Unknown M4_OUTLIER_METHOD: {M4_OUTLIER_METHOD!r}")

    print(f"   M4 outlier method={M4_OUTLIER_METHOD}, threshold={threshold:.2f}")
    print(f"   Unseen count statistics: min={int(unseen_arr.min())}, "
          f"q50={float(np.median(unseen_arr)):.1f}, "
          f"q95={float(np.quantile(unseen_arr, 0.95)):.1f}, "
          f"max={int(unseen_arr.max())}")

    n_flag = 0
    for (trace, unseen), uc in zip(trace_unseen_data, unseen_counts):
        if uc > threshold:
            case = trace.attributes["concept:name"]
            if M4_OUTLIER_METHOD == "percentile":
                detail = (f"{uc} unseen relations "
                          f"(>{threshold:.0f}, top-{M4_TOP_PERCENTILE*100:.0f}%)")
            elif M4_OUTLIER_METHOD == "iqr":
                detail = (f"{uc} unseen relations "
                          f"(>{threshold:.0f}, IQR k={M4_IQR_MULTIPLIER})")
            else:
                detail = f"{uc} unseen relations"
            record(case, "m4_footprint", uc, detail)
            n_flag += 1
    print(f"   Atzīmēts: {n_flag} trases ar neparastām tiešā-sekošana attiecībām "
          f"(no {len(unseen_counts)})")
    M4_UNSEEN_DISTRIBUTION = {
        "min":  int(unseen_arr.min()),
        "q25":  float(np.quantile(unseen_arr, 0.25)),
        "q50":  float(np.median(unseen_arr)),
        "q75":  float(np.quantile(unseen_arr, 0.75)),
        "q95":  float(np.quantile(unseen_arr, 0.95)),
        "q99":  float(np.quantile(unseen_arr, 0.99)),
        "max":  int(unseen_arr.max()),
        "mean": float(unseen_arr.mean()),
        "n":    int(len(unseen_arr)),
    }
    M4_THRESHOLD_USED = float(threshold)
except Exception as e:
    print(f"   !! kļūda: {e}")
    M4_UNSEEN_DISTRIBUTION = {}
    M4_THRESHOLD_USED = None


# M5 DFG novirze (lomu grupas references ar atkāpšanos uz globālo)
M5_SKIP = _os.environ.get("M5_SKIP", "0") == "1"
print("\nM5  Lietotāja DFG novirze (Iter4: lomu grupas/globālā references)...")
if M5_SKIP:
    print("   izlaists (M5_SKIP=1)")
elif "user" in df.columns and global_edges:
    n_flag = 0
    _m5_peer_used = 0
    _m5_global_used = 0
    user_counts = df.groupby("user")["case:concept:name"].nunique()
    valid_users = user_counts[user_counts >= DFG_USER_MIN_CASES].index
    for user in valid_users:
        sub = df[df["user"] == user]
        try:
            sub_fmt = pm4py.format_dataframe(
                sub.copy(),
                case_id="case:concept:name",
                activity_key="concept:name",
                timestamp_key="time:timestamp",
            )
            u_dfg, _, _ = pm4py.discover_dfg(sub_fmt)
            u_edges = set(u_dfg.keys())
        except Exception:
            continue

        # lomu grupas references izvēle
        peer_group_name, fallback_reason = _peer_idx.primary_group(user)
        if peer_group_name is not None:
            peers = _peer_idx.peer_users(user)
            peer_sub = df[df["user"].isin(peers)]
            try:
                peer_fmt = pm4py.format_dataframe(
                    peer_sub.copy(),
                    case_id="case:concept:name",
                    activity_key="concept:name",
                    timestamp_key="time:timestamp",
                )
                peer_dfg_obj, _, _ = pm4py.discover_dfg(peer_fmt)
                ref_edges = set(peer_dfg_obj.keys())
                baseline_label = f"lomu ({peer_group_name})"
                _m5_peer_used += 1
            except Exception:
                ref_edges = global_edges
                baseline_label = "globāls (peer DFG kļūda)"
                _m5_global_used += 1
        else:
            ref_edges = global_edges
            baseline_label = "globāls"
            _m5_global_used += 1

        if not ref_edges:
            ref_edges = global_edges
            baseline_label = "globāls (tukšs peer DFG)"

        union = u_edges | ref_edges
        if not union:
            continue
        jaccard = len(u_edges & ref_edges) / len(union)
        alien = u_edges - ref_edges
        if jaccard < (1 - DFG_JACCARD_THRESHOLD) or alien:
            record(None, "m5_dfg_divergence", 1 - jaccard,
                   f"Jaccard={jaccard:.2f}, {len(alien)} neparastas šķautnes "
                   f"[bāzlīnija: {baseline_label}]",
                   user=user)
            n_flag += 1
    print(f"   Atzīmēts: {n_flag} lietotāji ar novirzošu DFG "
          f"(lomu: {_m5_peer_used}, globāls: {_m5_global_used})")
else:
    print("   izlaists (nav 'user' kolonnas vai globāls DFG)")


# M7 trasu klasterizācija
M7_SKIP         = _os.environ.get("M7_SKIP", "0") == "1"
M7_MAX_CASES    = int(_os.environ.get("M7_MAX_CASES", "8000"))
print("\nM7  Trasa klasterizācija un izslīdeņi...")
if M7_SKIP:
    print("   izlaists (M7_SKIP=1)")
elif HAS_SKLEARN and len(pm4py_log) >= CLUSTER_MIN_SAMPLES:
    try:
        if len(pm4py_log) > M7_MAX_CASES:
            rng = np.random.default_rng(42)
            sample_idx = rng.choice(len(pm4py_log), size=M7_MAX_CASES, replace=False)
            sample_idx.sort()
            print(f"   Paraugs: {M7_MAX_CASES:,}/{len(pm4py_log):,} trases "
                  f"(DBSCAN O(n^2) atmiņas ierobežojums)")
        else:
            sample_idx = np.arange(len(pm4py_log))
        activity_vocab = sorted(df["concept:name"].unique())
        act_idx = {a: i for i, a in enumerate(activity_vocab)}
        feats = np.zeros((len(sample_idx), len(activity_vocab)), dtype=float)
        for row, i in enumerate(sample_idx):
            for e in pm4py_log[int(i)]:
                feats[row, act_idx[e["concept:name"]]] += 1
        length = feats.sum(axis=1, keepdims=True)
        feats_full = np.hstack([feats, length])
        scaled = StandardScaler().fit_transform(feats_full)
        labels = DBSCAN(eps=CLUSTER_EPS, min_samples=CLUSTER_MIN_SAMPLES).fit_predict(scaled)
        noise_local = np.where(labels == -1)[0]
        for row in noise_local:
            i = int(sample_idx[row])
            case = pm4py_log[i].attributes["concept:name"]
            record(case, "m7_trace_cluster", 1.0,
                   f"DBSCAN noise (eps={CLUSTER_EPS}, len={int(length[row][0])})")
        print(f"   Atzīmēts: {len(noise_local)} izslīdeņa trases "
              f"(klasteri={len(set(labels)) - (1 if -1 in labels else 0)})")
    except Exception as e:
        print(f"   !! kļūda: {e}")
else:
    print("   izlaists (sklearn not available or too few traces)")


# M8 Markova bigramas
print("\nM8  Markova bigramu varbūtība...")
try:
    bigram_counts: Counter = Counter()
    start_counts: Counter = Counter()
    for trace in pm4py_log:
        acts = trace_activities(trace)
        if not acts:
            continue
        start_counts[acts[0]] += 1
        for a, b in zip(acts, acts[1:]):
            bigram_counts[(a, b)] += 1
    vocab = df["concept:name"].unique()
    V = len(vocab)
    out_counts = Counter()
    for (a, _b), c in bigram_counts.items():
        out_counts[a] += c
    def trans_logprob(a, b):
        num = bigram_counts.get((a, b), 0) + 1
        den = out_counts.get(a, 0) + V
        return math.log(num / den)
    total_starts = sum(start_counts.values()) or 1
    def start_logprob(a):
        return math.log((start_counts.get(a, 0) + 1) / (total_starts + V))
    trace_ll = []
    for trace in pm4py_log:
        acts = trace_activities(trace)
        if not acts:
            trace_ll.append(0.0)
            continue
        ll = start_logprob(acts[0])
        for a, b in zip(acts, acts[1:]):
            ll += trans_logprob(a, b)
        trace_ll.append(ll / max(1, len(acts)))
    arr = np.array(trace_ll)
    cutoff = np.quantile(arr, BIGRAM_BOTTOM_PERCENTILE)
    n_flag = 0
    for i, ll in enumerate(trace_ll):
        if ll <= cutoff:
            case = pm4py_log[i].attributes["concept:name"]
            record(case, "m8_markov_bigram", -ll,
                   f"log-likelihood/event={ll:.2f} (cutoff={cutoff:.2f})")
            n_flag += 1
    print(f"   Atzīmēts: {n_flag} trases (bottom {BIGRAM_BOTTOM_PERCENTILE*100:.0f}%)")
except Exception as e:
    print(f"   !! kļūda: {e}")


# M9 variāciju garā aste (lomu grupas variāciju sadalījums, leave-one-out)
print("\nM9  Variāciju garā aste (Iter4: lomu grupas/globālā bāzlīnija)...")

def _normalise_variants(v) -> dict[tuple, int]:
    if not isinstance(v, dict):
        return {}
    out: dict = {}
    for k, val in v.items():
        if isinstance(k, tuple):
            key = k
        elif isinstance(k, str):
            key = tuple(k.split(",")) if "," in k else (k,)
        else:
            key = tuple(k) if hasattr(k, "__iter__") else (str(k),)
        count = len(val) if isinstance(val, (list, tuple)) else int(val)
        out[key] = out.get(key, 0) + count
    return out

def _compute_tail_variants(v_counts: dict[tuple, int]) -> set[tuple]:
    total = sum(v_counts.values()) or 1
    sorted_v = sorted(v_counts.items(), key=lambda kv: -kv[1])
    cum = 0
    tail: set[tuple] = set()
    for v, c in sorted_v:
        cum += c
        if cum / total >= (1 - VARIANT_LONG_TAIL_QUANTILE):
            tail.add(v)
    tail |= {v for v, c in v_counts.items() if c <= VARIANT_MIN_COUNT}
    return tail

try:
    # globālais variantu sadalījums (atkāpšanās)
    global_variants = pm4py.get_variants(formatted)
    global_v_counts = _normalise_variants(global_variants)
    global_tail_variants = _compute_tail_variants(global_v_counts)

    _user_trace_variants: dict[str, Counter[tuple]] = defaultdict(Counter)
    for trace in pm4py_log:
        acts = trace_activities(trace)
        u = case_user.loc[trace.attributes["concept:name"]] if case_user is not None else None
        if u:
            _user_trace_variants[u][acts] += 1

    _group_v_counts_cache: dict[str, dict[tuple, int]] = {}

    def _get_peer_v_counts(user: str) -> dict[tuple, int] | None:
        group, _ = _peer_idx.primary_group(user)
        if group is None:
            return None
        if group not in _group_v_counts_cache:
            members = _group_to_users.get(group, set())
            grp_df = df[df["user"].isin(members)]
            if len(grp_df) == 0:
                _group_v_counts_cache[group] = {}
            else:
                try:
                    grp_fmt = pm4py.format_dataframe(
                        grp_df.copy(),
                        case_id="case:concept:name",
                        activity_key="concept:name",
                        timestamp_key="time:timestamp",
                    )
                    grp_variants = pm4py.get_variants(grp_fmt)
                    _group_v_counts_cache[group] = _normalise_variants(grp_variants)
                except Exception:
                    _group_v_counts_cache[group] = {}
        full_counts = dict(_group_v_counts_cache[group])
        # leave-one-out: atņem lietotāja paša variantu skaitus
        user_counts_local = _user_trace_variants.get(user, {})
        for v, c in user_counts_local.items():
            if v in full_counts:
                full_counts[v] = max(0, full_counts[v] - c)
        return full_counts

    n_flag = 0
    _m9_peer_used = 0
    _m9_global_used = 0
    for trace in pm4py_log:
        acts = trace_activities(trace)
        case = trace.attributes["concept:name"]
        u = case_user.loc[case] if case_user is not None and case in case_user.index else None
        if u:
            peer_vc = _get_peer_v_counts(u)
            if peer_vc is not None and peer_vc:
                tail = _compute_tail_variants(peer_vc)
                used_peer = True
                _m9_peer_used += 1
            else:
                tail = global_tail_variants
                used_peer = False
                _m9_global_used += 1
        else:
            tail = global_tail_variants
            used_peer = False
            _m9_global_used += 1

        if acts in tail:
            local_vc = (_get_peer_v_counts(u) if u and _get_peer_v_counts(u) else global_v_counts)
            base_label = f"lomas ({_peer_idx.primary_group(u)[0]})" if used_peer else "globāls"
            record(case, "m9_variant_long_tail", 1.0,
                   f"variant count={local_vc.get(acts, 0)} [{base_label}]")
            n_flag += 1
    print(f"   Atzīmēts: {n_flag} trases garajā astē "
          f"(lomu: {_m9_peer_used}/{len(pm4py_log)} trases, "
          f"globāls: {_m9_global_used})")
except Exception as e:
    print(f"   !! kļūda: {e}")


# M10 ilguma izslīdeņi (ilguma bāzlīnija per lomu grupā)
print("\nM10  Ilguma izslīdeņi (Iter4: lomu grupas/globālā bāzlīnija)...")
try:
    durations = (df.groupby("case:concept:name")["time:timestamp"]
                   .agg(lambda s: (s.max() - s.min()).total_seconds()))

    # globālie sliekšņi (atkāpšanās)
    hi_global = durations.quantile(DURATION_UPPER_QUANTILE)
    lo_global = durations.quantile(DURATION_LOWER_QUANTILE)

    _group_durations_cache: dict[str, pd.Series] = {}

    def _get_peer_duration_bounds(user: str) -> tuple[float, float] | None:
        group, _ = _peer_idx.primary_group(user)
        if group is None:
            return None
        if group not in _group_durations_cache:
            members = _group_to_users.get(group, set())
            peers = members - {user}
            peer_cases = df[df["user"].isin(peers)]["case:concept:name"].unique()
            if len(peer_cases) < 10:  # par maz gadījumu ticamiem kvantiļiem
                _group_durations_cache[group] = pd.Series(dtype=float)
            else:
                _group_durations_cache[group] = durations[
                    durations.index.isin(peer_cases)
                ]
        peer_durs = _group_durations_cache[group]
        if len(peer_durs) < 10:
            return None
        return (float(peer_durs.quantile(DURATION_UPPER_QUANTILE)),
                float(peer_durs.quantile(DURATION_LOWER_QUANTILE)))

    n_flag = 0
    _m10_peer_used = 0
    _m10_global_used = 0
    for case_id, d in durations.items():
        u = case_user.loc[case_id] if case_user is not None and case_id in case_user.index else None
        if u:
            bounds = _get_peer_duration_bounds(u)
        else:
            bounds = None
        if bounds is not None:
            hi, lo = bounds
            base_label = f"lomu ({_peer_idx.primary_group(u)[0]})"
            _m10_peer_used += 1
        else:
            hi, lo = hi_global, lo_global
            base_label = "globāls"
            _m10_global_used += 1

        if d >= hi:
            record(case_id, "m10_case_duration", d,
                   f"ilgums={d:.0f}s (top {(1-DURATION_UPPER_QUANTILE)*100:.0f}% [{base_label}])")
            n_flag += 1
        elif d <= lo:
            record(case_id, "m10_case_duration", -d,
                   f"ilgums={d:.0f}s (apakšējie {DURATION_LOWER_QUANTILE*100:.0f}% [{base_label}])")
            n_flag += 1
    print(f"   Atzīmēts: {n_flag} gadījumi "
          f"(lomu grupas: {_m10_peer_used}/{len(durations)} gadījumi, "
          f"globāls: {_m10_global_used})")
except Exception as e:
    print(f"   !! kļūda: {e}")


# M11 koncepcijas dreifs
print("\nM11  Koncepcijas dreifs (dienas DFG)...")
try:
    df["_bucket"] = df["time:timestamp"].dt.floor(DRIFT_BUCKET)
    buckets = sorted(df["_bucket"].unique())
    prev_edges = None
    prev_bucket = None
    drift_days = []
    for b in buckets:
        sub = df[df["_bucket"] == b]
        if sub["case:concept:name"].nunique() < 3:
            continue
        try:
            sub_fmt = pm4py.format_dataframe(
                sub.copy(),
                case_id="case:concept:name",
                activity_key="concept:name",
                timestamp_key="time:timestamp",
            )
            dfg_b, _, _ = pm4py.discover_dfg(sub_fmt)
            edges_b = set(dfg_b.keys())
        except Exception:
            continue
        if prev_edges is not None and (edges_b or prev_edges):
            jac = len(edges_b & prev_edges) / len(edges_b | prev_edges) if (edges_b | prev_edges) else 1
            if (1 - jac) > DRIFT_JACCARD_THRESHOLD:
                drift_days.append((b, prev_bucket, jac))
                record(None, "m11_concept_drift", 1 - jac,
                       f"diena {pd.Timestamp(b).date()} vs. {pd.Timestamp(prev_bucket).date()}: "
                       f"Jaccard={jac:.2f}",
                       user="")
        prev_edges = edges_b
        prev_bucket = b
    df = df.drop(columns=["_bucket"])
    print(f"   Atzīmēts: {len(drift_days)} dienas ar dreifu (Jaccard dist > {DRIFT_JACCARD_THRESHOLD})")
except Exception as e:
    print(f"   !! kļūda: {e}")


# M12 darba nodošana
print("\nM12  Darba nodošanas tīkla anomālijas...")
try:
    sna_df = df.rename(columns={"user": "org:resource"}).copy()
    sna_fmt = pm4py.format_dataframe(
        sna_df,
        case_id="case:concept:name",
        activity_key="concept:name",
        timestamp_key="time:timestamp",
    )
    case_resources = sna_df.groupby("case:concept:name")["org:resource"].nunique()
    multi = case_resources[case_resources >= HANDOVER_MIN_USERS].index
    if len(multi) == 0:
        print("   izlaists (nevienā gadījumā nav >= 3 unikālu lietotāju)")
    else:
        sub = sna_fmt[sna_fmt["case:concept:name"].isin(multi)]
        ho = pm4py.discover_handover_of_work_network(sub)
        edges = getattr(ho, "connections", None) or getattr(ho, "values", None) or {}
        if not edges and isinstance(ho, dict):
            edges = ho
        if edges:
            weights = np.array(list(edges.values()), dtype=float)
            cutoff = np.quantile(weights, HANDOVER_EDGE_QUANTILE) if len(weights) else 0
            rare = [(k, v) for k, v in edges.items() if v <= cutoff]
            for (a, b), w in rare:
                record(None, "m12_handover", w,
                       f"reta nodošana {a} -> {b} (svars={w:.3f})",
                       user="")
            print(f"   Atzīmēts: {len(rare)} reti nodošanas gadījumi")
        else:
            print("   (handover tīkls tukšs)")
except Exception as e:
    print(f"   !! kļūda: {e}")


# Apkopošana un lietotāju riska novērtējums
print("\nApkopojam anomāliju punktus...")
anomalies_df = pd.DataFrame(anomaly_rows)
if anomalies_df.empty:
    anomalies_df = pd.DataFrame(
        columns=["case", "user", "method", "severity", "score", "detail"]
    )

SEV_POINTS = {"HIGH": 10, "MEDIUM": 5, "LOW": 1}
if not anomalies_df.empty:
    anomalies_df["risk_pts"] = anomalies_df["severity"].map(SEV_POINTS).fillna(0)
    user_risk_all = (anomalies_df[anomalies_df["user"] != ""]
                     .groupby("user").agg(
                         risk_score=("risk_pts", "sum"),
                         high_count=("severity", lambda s: (s == "HIGH").sum()),
                         med_count=("severity", lambda s: (s == "MEDIUM").sum()),
                         low_count=("severity", lambda s: (s == "LOW").sum()),
                         method_types=("method", lambda s: ", ".join(sorted(set(s)))),
                     )
                     .sort_values("risk_score", ascending=False)
                     .reset_index())
    user_risk_all["method_count"] = user_risk_all["method_types"].apply(
        lambda s: len([m for m in s.split(", ") if m])
    )
    user_risk_all["passes_threshold"] = (
        (user_risk_all["risk_score"] >= USER_RISK_MIN_SCORE) &
        (user_risk_all["method_count"] >= USER_RISK_MIN_METHODS)
    )
    user_risk = user_risk_all[user_risk_all["passes_threshold"]].copy()
    user_risk = user_risk.drop(columns=["passes_threshold"]).reset_index(drop=True)
    user_risk["primary_group"] = user_risk["user"].map(
        lambda u: _peer_group_map.get(u, {}).get("primary_group", None)
    )
    user_risk["peer_baseline_used"] = user_risk["user"].map(
        lambda u: _peer_group_map.get(u, {}).get("peer_baseline_used", False)
    )
else:
    cols = ["user","risk_score","high_count","med_count","low_count","method_types","method_count"]
    user_risk_all = pd.DataFrame(columns=cols + ["passes_threshold"])
    user_risk = pd.DataFrame(columns=cols + ["primary_group", "peer_baseline_used"])

print(f"   Kopā: {len(anomalies_df):,} anomālijas, "
      f"{len(user_risk_all):,} lietotāji ar signāliem "
      f"(no tiem {len(user_risk):,} pāri sliekšņiem "
      f"score>={USER_RISK_MIN_SCORE}, methods>={USER_RISK_MIN_METHODS})")


# HTML pārskats
def esc(x) -> str:
    return html.escape(str(x))

HTML_HEAD = """<!DOCTYPE html>
<html lang="lv"><head><meta charset="utf-8">
<title>Procesu izraces anomāliju pārskats (v2 Iter4)</title>
<script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
<style>
body{background:#0b0f17;color:#c8cdd5;font:14px system-ui,sans-serif;margin:0;padding:32px;}
h1{color:#fff;font-size:24px;margin:0 0 4px;}
h2{color:#fff;font-size:18px;margin:32px 0 12px;border-bottom:1px solid #1e2a3a;padding-bottom:6px;}
.subtitle{color:#8a94a5;margin-bottom:24px;}
.stats-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin-bottom:20px;}
.stat-card{background:#111827;border:1px solid #1e2a3a;border-radius:8px;padding:14px;}
.stat-value{font-size:26px;color:#fff;font-weight:600;}
.stat-label{color:#6b7a8d;font-size:12px;margin-top:4px;}
table{width:100%;border-collapse:collapse;background:#111827;border:1px solid #1e2a3a;border-radius:8px;overflow:hidden;}
th,td{padding:8px 12px;text-align:left;border-bottom:1px solid #1e2a3a;font-size:13px;}
th{background:#0d1520;color:#8a94a5;font-weight:500;text-transform:uppercase;font-size:11px;letter-spacing:.5px;}
tr:last-child td{border-bottom:0;}
.sev-high{color:#ef4444;font-weight:600;}
.sev-med{color:#f59e0b;font-weight:600;}
.sev-low{color:#22c55e;}
.risk-bar{display:inline-block;width:80px;height:8px;background:#1e2a3a;border-radius:4px;overflow:hidden;vertical-align:middle;margin-right:6px;}
.risk-fill{height:100%;}
.footer{color:#6b7a8d;font-size:12px;margin-top:40px;border-top:1px solid #1e2a3a;padding-top:12px;}
.chart-container{background:#111827;border:1px solid #1e2a3a;border-radius:8px;padding:12px;margin-bottom:20px;}
.peer-tag{background:#1e2a3a;border-radius:4px;padding:1px 5px;font-size:11px;color:#60a5fa;}
</style></head><body>
"""

parts = [HTML_HEAD]
parts.append('<h1>Procesu izraces anomāliju pārskats — v2 (Iter4)</h1>')
_m4_label = (f"percentile top-{M4_TOP_PERCENTILE*100:.0f}%"
             if M4_OUTLIER_METHOD == "percentile"
             else f"IQR k={M4_IQR_MULTIPLIER}"
             if M4_OUTLIER_METHOD == "iqr"
             else "binary (>0)")
_excl_label = f"Izslēgti: {sorted(EXCLUDED_USERS)}" if EXCLUDED_USERS else "izslēgšana atspējota"
_peer_label = "aktīva" if not ITER4_SKIP_PEER and _group_to_users else "atspējota vai bez datiem"
parts.append('<div class="subtitle">11 procesu izraces metožu kopsavilkums. '
             f'Riska sliekšņi: <code>risk_score &ge; {USER_RISK_MIN_SCORE}</code> '
             f'UN <code>&ge; {USER_RISK_MIN_METHODS}</code> dažādu metožu signāli. '
             f'M4: <code>{_m4_label}</code>. '
             f'{esc(_excl_label)}. '
             f'Lomu grupas bāzlīnija (M5/M9/M10): {_peer_label}.</div>')

parts.append('<div class="stats-row">')
parts.append(f'<div class="stat-card"><div class="stat-value">{len(df):,}</div>'
             f'<div class="stat-label">Notikumi (pēc filtra)</div></div>')
parts.append(f'<div class="stat-card"><div class="stat-value">{df["case:concept:name"].nunique():,}</div>'
             f'<div class="stat-label">Gadījumi</div></div>')
parts.append(f'<div class="stat-card"><div class="stat-value">'
             f'{df["user"].nunique() if "user" in df.columns else 0}</div>'
             f'<div class="stat-label">Lietotāji</div></div>')
parts.append(f'<div class="stat-card"><div class="stat-value">{len(anomalies_df):,}</div>'
             f'<div class="stat-label">Anomālijas</div></div>')
parts.append(f'<div class="stat-card"><div class="stat-value">{len(user_risk):,}</div>'
             f'<div class="stat-label">Riska lietotāji (filtrēti)</div></div>')
parts.append(f'<div class="stat-card"><div class="stat-value">{len(user_risk_all):,}</div>'
             f'<div class="stat-label">Visi ar signāliem</div></div>')
parts.append('</div>')

parts.append('<h2>Metožu kopsavilkums</h2>')
parts.append('<table><thead><tr><th>Metode</th><th>Apraksts</th><th>Smagums</th>'
             '<th>Anomāliju skaits</th></tr></thead><tbody>')
method_counts = anomalies_df["method"].value_counts().to_dict() if not anomalies_df.empty else {}
for m in SEVERITY.keys():
    sev = SEVERITY[m]
    sev_class = {"HIGH": "sev-high", "MEDIUM": "sev-med", "LOW": "sev-low"}[sev]
    count = method_counts.get(m, 0)
    label = METHOD_LABELS_LV.get(m, m)
    parts.append(f'<tr><td><code>{esc(m)}</code></td><td>{esc(label)}</td>'
                 f'<td class="{sev_class}">{esc(sev)}</td>'
                 f'<td>{count:,}</td></tr>')
parts.append('</tbody></table>')

if not user_risk.empty:
    parts.append(f'<h2>Lietotāju riska ranžējums '
                 f'(score &ge; {USER_RISK_MIN_SCORE}, methods &ge; {USER_RISK_MIN_METHODS})</h2>')
    parts.append('<table><thead><tr>')
    parts.append('<th>Vieta</th><th>Lietotājs</th><th>Riska punkti</th>'
                 '<th>AUGSTS</th><th>VID.</th><th>ZEMS</th>'
                 '<th>Lomu grupa</th><th>Metodes</th>')
    parts.append('</tr></thead><tbody>')
    max_risk = user_risk["risk_score"].max() or 1
    for rank, (_, row) in enumerate(user_risk.head(30).iterrows(), 1):
        pct = row["risk_score"] / max_risk * 100
        bar = "#ef4444" if row["high_count"] > 0 else "#f59e0b" if row["med_count"] > 0 else "#22c55e"
        pg = row.get("primary_group", None)
        peer_used = bool(row.get("peer_baseline_used", False))
        pg_html = (f'<span class="peer-tag">{esc(pg)}</span>' if pg
                   else '<span style="color:#6b7a8d">globāls</span>')
        parts.append(f'<tr>')
        parts.append(f'<td>{rank}</td>')
        parts.append(f'<td><strong>{esc(row["user"])}</strong></td>')
        parts.append(f'<td><div class="risk-bar"><div class="risk-fill" '
                     f'style="width:{pct:.0f}%;background:{bar}"></div></div> '
                     f'{int(row["risk_score"])}</td>')
        parts.append(f'<td class="sev-high">{int(row["high_count"])}</td>')
        parts.append(f'<td class="sev-med">{int(row["med_count"])}</td>')
        parts.append(f'<td class="sev-low">{int(row["low_count"])}</td>')
        parts.append(f'<td>{pg_html}</td>')
        parts.append(f'<td style="font-size:12px;color:#6b7a8d">{esc(row["method_types"])}</td>')
        parts.append('</tr>')
    parts.append('</tbody></table>')
elif not user_risk_all.empty:
    parts.append(f'<h2>Lietotāju riska ranžējums '
                 f'(score &ge; {USER_RISK_MIN_SCORE}, methods &ge; {USER_RISK_MIN_METHODS})</h2>')
    parts.append('<div class="subtitle">Neviens lietotājs nepārsniedza '
                 'multi-evidence sliekšņus. Skatīt zemāk pilno sarakstu.</div>')

if not user_risk_all.empty:
    parts.append(f'<details style="margin-top:20px"><summary style="cursor:pointer;'
                 f'color:#8a94a5;font-size:13px">Visi lietotāji ar signāliem '
                 f'({len(user_risk_all)}) — ietver tos, kas '
                 f'NEPĀRsniedz sliekšņus</summary>')
    parts.append('<table style="margin-top:8px"><thead><tr>')
    parts.append('<th>Lietotājs</th><th>Riska punkti</th>'
                 '<th>AUGSTS</th><th>VID.</th><th>ZEMS</th>'
                 '<th>Metožu skaits</th><th>Metodes</th><th>Status</th>')
    parts.append('</tr></thead><tbody>')
    for _, row in user_risk_all.iterrows():
        passes = bool(row["passes_threshold"])
        status_html = ('<span class="sev-low">virs sliekšņa</span>' if passes
                       else '<span style="color:#6b7a8d">zem sliekšņa</span>')
        row_style = "" if passes else ' style="opacity:0.55"'
        parts.append(f'<tr{row_style}>')
        parts.append(f'<td>{esc(row["user"])}</td>')
        parts.append(f'<td>{int(row["risk_score"])}</td>')
        parts.append(f'<td class="sev-high">{int(row["high_count"])}</td>')
        parts.append(f'<td class="sev-med">{int(row["med_count"])}</td>')
        parts.append(f'<td class="sev-low">{int(row["low_count"])}</td>')
        parts.append(f'<td>{int(row["method_count"])}</td>')
        parts.append(f'<td style="font-size:12px;color:#6b7a8d">{esc(row["method_types"])}</td>')
        parts.append(f'<td>{status_html}</td>')
        parts.append('</tr>')
    parts.append('</tbody></table></details>')

if not anomalies_df.empty:
    sys_signals = anomalies_df[anomalies_df["method"].isin(
        ["m11_concept_drift", "m12_handover"])]
    if not sys_signals.empty:
        parts.append('<h2>Sistēmas līmeņa signāli (ne per-lietotāja)</h2>')
        parts.append('<div class="subtitle">M11 koncepcijas dreifa dienas '
                     'un M12 retās handover-šķautnes — žurnāla globāli '
                     'signāli, kas nepiedalās lietotāju ranžējumā.</div>')
        parts.append('<table><thead><tr>')
        parts.append('<th>Metode</th><th>Smagums</th><th>Detaļas</th>')
        parts.append('</tr></thead><tbody>')
        for _, row in sys_signals.iterrows():
            sev_class = {"HIGH": "sev-high", "MEDIUM": "sev-med",
                         "LOW": "sev-low"}.get(row["severity"], "")
            parts.append('<tr>')
            parts.append(f'<td><code>{esc(row["method"])}</code></td>')
            parts.append(f'<td class="{sev_class}">{esc(row["severity"])}</td>')
            parts.append(f'<td style="font-size:12px;color:#8a94a5">'
                         f'{esc(row["detail"])}</td>')
            parts.append('</tr>')
        parts.append('</tbody></table>')

if not anomalies_df.empty:
    parts.append('<h2>Visas konstatētās anomālijas</h2>')
    parts.append('<table><thead><tr>')
    parts.append('<th>Lietotājs</th><th>Gadījums</th><th>Metode</th>'
                 '<th>Smagums</th><th>Detaļas</th>')
    parts.append('</tr></thead><tbody>')
    sdf = anomalies_df.copy()
    sdf["_sev_rank"] = sdf["severity"].map(sev_rank)
    sdf = sdf.sort_values(["_sev_rank", "score"], ascending=[False, False])
    for _, row in sdf.head(500).iterrows():
        sev_class = {"HIGH": "sev-high", "MEDIUM": "sev-med", "LOW": "sev-low"}.get(row["severity"], "")
        parts.append('<tr>')
        parts.append(f'<td><strong>{esc(row["user"])}</strong></td>')
        parts.append(f'<td style="font-family:monospace;font-size:11px;color:#8a94a5">'
                     f'{esc(row["case"][:80])}</td>')
        parts.append(f'<td>{esc(row["method"])}</td>')
        parts.append(f'<td class="{sev_class}">{esc(row["severity"])}</td>')
        parts.append(f'<td style="font-size:12px;color:#8a94a5">{esc(row["detail"])}</td>')
        parts.append('</tr>')
    parts.append('</tbody></table>')
    if len(sdf) > 500:
        parts.append(f'<div class="subtitle">Rādīti 500 no {len(sdf):,} ierakstiem.</div>')

parts.append(f'<div class="footer">Analīzes cauruļvads v2 Iter4: PM4Py + sklearn &middot; '
             f'{len(SEVERITY)} metodes &middot; '
             f'ievades datne: <code>{esc(CSV_FILE.name)}</code></div>')
parts.append('</body></html>')

html_path = OUTPUT_DIR / "anomaly_report_v2.html"
html_path.write_text("".join(parts), encoding="utf-8")
print(f"\nHTML -> {html_path}")


# Mašīnlasāms kopsavilkums (summary.json)
summary = {
    "version": "v2-iter4",
    "input":   str(CSV_FILE),
    "events":  int(len(df)),
    "events_before_exclusion": int(_events_before_excl),
    "events_excluded": int(_excl_count),
    "cases":   int(df["case:concept:name"].nunique()),
    "users":   int(df["user"].nunique()) if "user" in df.columns else 0,
    "severity_map": SEVERITY,
    "method_labels": METHOD_LABELS_LV,
    "per_method_counts": method_counts,
    "risk_thresholds": {
        "USER_RISK_MIN_SCORE":   USER_RISK_MIN_SCORE,
        "USER_RISK_MIN_METHODS": USER_RISK_MIN_METHODS,
    },
    "m4_calibration": {
        "method":          M4_OUTLIER_METHOD,
        "top_percentile":  M4_TOP_PERCENTILE,
        "iqr_multiplier":  M4_IQR_MULTIPLIER,
        "threshold_used":  M4_THRESHOLD_USED,
    },
    "m4_unseen_distribution": M4_UNSEEN_DISTRIBUTION,
    "iter4_config": {
        "excluded_users":         sorted(EXCLUDED_USERS),
        "skip_exclusions":        ITER4_SKIP_EXCLUSIONS,
        "skip_peer":              ITER4_SKIP_PEER,
        "ldap_csv":               str(LDAP_CSV_PATH),
        "ldap_groups_loaded":     len(_group_to_users),
        "ldap_users_loaded":      len(_user_to_groups),
        "ldap_min_members":       LDAP_MIN_MEMBERS,
        "peer_min_active":        PEER_MIN_ACTIVE,
        "peer_min_events":        PEER_MIN_EVENTS,
    },
    "peer_group_map": _peer_group_map,
    "flagged_users": sorted(anomalies_df.loc[anomalies_df["user"] != "", "user"].unique().tolist()),
    "flagged_cases": sorted(anomalies_df.loc[anomalies_df["case"] != "", "case"].unique().tolist()),
    "user_risk": user_risk.to_dict(orient="records"),
    "user_risk_all_unfiltered": user_risk_all.to_dict(orient="records"),
    "anomalies_sample": anomalies_df.head(2000).to_dict(orient="records"),
}
summary_path = OUTPUT_DIR / "summary.json"
summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
print(f"JSON -> {summary_path}")

print("\n✓ Gatavs.")
