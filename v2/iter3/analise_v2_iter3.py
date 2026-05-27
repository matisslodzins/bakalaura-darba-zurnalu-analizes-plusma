"""Procesu izraces anomāliju noteikšana Samba audita žurnālos (v2, iter3)."""

from __future__ import annotations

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

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


# Konfigurācija un sliekšņi
CSV_FILE   = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("event_log.csv")
OUTPUT_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TOKEN_FITNESS_THRESHOLD    = 0.80   # token replay fitness slieksnis
ALIGNMENT_FITNESS_THRESHOLD = 0.80  # alignment fitness slieksnis
LOG_SKELETON_NOISE         = 0.00   # paturēt visus ierobežojumus
LOG_SKELETON_MAX_DEV       = 0     # >0 noviržu = pārkāpums

DFG_USER_MIN_CASES         = 5      # izlaist lietotājus ar par maz vēstures
DFG_JACCARD_THRESHOLD      = 0.35   # būtiska novirze no globāla

CLUSTER_EPS                = 0.75   # DBSCAN apkārtnes rādiuss (mērogotā telpā)
CLUSTER_MIN_SAMPLES        = 5

BIGRAM_BOTTOM_PERCENTILE   = 0.01   # sliktākais 1% trasu pēc log-ticamības

VARIANT_LONG_TAIL_QUANTILE = 0.05   # kumulatīvā seguma slieksnis
VARIANT_MIN_COUNT          = 1      # count==1 vienmēr garā aste

DURATION_UPPER_QUANTILE    = 0.99
DURATION_LOWER_QUANTILE    = 0.01

DRIFT_BUCKET               = "1D"   # dienas DFG
DRIFT_JACCARD_THRESHOLD    = 0.30   # dienu šķautņu kopu atšķirība

HANDOVER_MIN_USERS         = 3      # tikai daudzlietotāju gadījumi
HANDOVER_EDGE_QUANTILE     = 0.05   # retas nodošanas šķautnes

# multi-evidence riska sliekšņi: lietotājs ranžējumā tikai ja score un metožu skaits pāri sliekšņiem
import os as _os_iter2
USER_RISK_MIN_SCORE   = int(_os_iter2.environ.get("USER_RISK_MIN_SCORE", "15"))
USER_RISK_MIN_METHODS = int(_os_iter2.environ.get("USER_RISK_MIN_METHODS", "2"))

# M4 footprint outlier slieksnis: binary|percentile|iqr (noklusējums percentile 5%)
M4_OUTLIER_METHOD     = _os_iter2.environ.get("M4_OUTLIER_METHOD", "percentile")
M4_TOP_PERCENTILE     = float(_os_iter2.environ.get("M4_TOP_PERCENTILE", "0.05"))
M4_IQR_MULTIPLIER     = float(_os_iter2.environ.get("M4_IQR_MULTIPLIER", "1.5"))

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
    "m5_dfg_divergence":     "DFG novirze (lietotājs vs. globāls)",
    "m7_trace_cluster":      "Klasterizācijas izslīdējs",
    "m8_markov_bigram":      "Markova bigramu varbūtība",
    "m9_variant_long_tail":  "Variāciju garā aste",
    "m10_case_duration":     "Ilguma izslīdējs",
    "m11_concept_drift":     "Koncepcijas dreifs",
    "m12_handover":          "Darba nodošanas (SNA)",
}


def sev_rank(sev: str) -> int:
    return {"HIGH": 3, "MEDIUM": 2, "LOW": 1}.get(sev, 0)


# Notikumu žurnāla ielāde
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
print(f"   {len(pm4py_log):,} trasas")

# Petri tīkls (Inductive Miner) — M1, M2
net, im, fm = pm4py.discover_petri_net_inductive(formatted)
print("   Izrakts Petri tīkls (Inductive Miner)")

# Globāls DFG — M5, M11
global_dfg, global_sa, global_ea = pm4py.discover_dfg(formatted)
global_edges = set(global_dfg.keys())
print(f"   Globāls DFG: {len(global_edges)} šķautnes")

def trace_activities(trace) -> tuple:
    return tuple(e["concept:name"] for e in trace)

case_user = (df.groupby("case:concept:name")["user"].first()
             if "user" in df.columns else None)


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
    print(f"   Atzīmēts: {n_flag} trasas ar fitness < {TOKEN_FITNESS_THRESHOLD}")
except Exception as e:
    if str(e) == "skipped":
        pass
    else:
        print(f"   !! kļūda: {e}")


# M2 alignment
import os as _os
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
    print(f"   Aprēķinām izlīdzināšanu {len(sample_log)} variantiem "
          f"(sedz {sum(len(t) for _, t in top_variants):,} trasas)")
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
    print(f"   Atzīmēts: {n_flag} trasas ar alignment fitness "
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
        print(f"   Atzīmēts: {n_flag} trasas ar skelet-pārkāpumiem")
    except Exception as e:
        print(f"   !! kļūda: {e}")


# M4 footprint
print("\nM4  Footprint-matricas novirze...")
try:
    footprints = pm4py.discover_footprints(formatted)
    # discover_footprints atgriež sarakstu (pa trasēm) vai vienu dict
    if isinstance(footprints, list):
        global_fp = None
        trace_fps = footprints
    else:
        global_fp = footprints
        trace_fps = pm4py.discover_footprints(pm4py_log)
        if not isinstance(trace_fps, list):
            trace_fps = [trace_fps] * len(pm4py_log)
    if global_fp is None:
        # veidot apvienojumu kā globālo atsauci
        global_df = {"sequence": set(), "parallel": set()}
        for fp in trace_fps:
            global_df["sequence"].update(fp.get("sequence", set()))
            global_df["parallel"].update(fp.get("parallel", set()))
        global_fp = global_df
    # outlier-bāzēta marķēšana: aprēķina unseen_count, nosaka slieksni, atzīmē tikai virs sliekšņa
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
        threshold = 0.0  # binārs slieksnis: atzīmē, ja > 0
    elif M4_OUTLIER_METHOD == "percentile":
        threshold = float(np.quantile(unseen_arr, 1 - M4_TOP_PERCENTILE))
    elif M4_OUTLIER_METHOD == "iqr":
        q1, q3 = np.quantile(unseen_arr, [0.25, 0.75])
        threshold = float(q3 + M4_IQR_MULTIPLIER * (q3 - q1))
    else:
        raise ValueError(f"Unknown M4_OUTLIER_METHOD: {M4_OUTLIER_METHOD!r} "
                         "(expected 'binary', 'percentile', or 'iqr')")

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
    print(f"   Atzīmēts: {n_flag} trasas ar neparastām tiešā-sekošana attiecībām "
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


# M5 DFG novirze
M5_SKIP = _os.environ.get("M5_SKIP", "0") == "1"
print("\nM5  Lietotāja DFG novirze no globāla...")
if M5_SKIP:
    print("   izlaists (M5_SKIP=1)")
elif "user" in df.columns and global_edges:
    n_flag = 0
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
        union = u_edges | global_edges
        if not union:
            continue
        jaccard = len(u_edges & global_edges) / len(union)
        # zems Jaccard = novirze; arī atzīmē lietotāja, bet ne globālas šķautnes
        alien = u_edges - global_edges
        if jaccard < (1 - DFG_JACCARD_THRESHOLD) or alien:
            record(None, "m5_dfg_divergence", 1 - jaccard,
                   f"Jaccard={jaccard:.2f}, {len(alien)} neparastas šķautnes",
                   user=user)
            n_flag += 1
    print(f"   Atzīmēts: {n_flag} lietotāji ar novirzošu DFG")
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
            print(f"   Paraugs: {M7_MAX_CASES:,}/{len(pm4py_log):,} trasas "
                  f"(DBSCAN O(n²) atmiņas ierobežojums)")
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
        print(f"   Atzīmēts: {len(noise_local)} izslīdeņa trasas "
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
    # rindu-normalizēta pārejas varbūtība ar Laplasa izlīdzināšanu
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
        # garuma normalizācija salīdzināmībai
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
    print(f"   Atzīmēts: {n_flag} trasas (bottom {BIGRAM_BOTTOM_PERCENTILE*100:.0f}%)")
except Exception as e:
    print(f"   !! kļūda: {e}")


# M9 variāciju garā aste
print("\nM9  Variāciju garā aste...")
try:
    variants = pm4py.get_variants(formatted)
    # pm4py atgriež dict[variant_tuple -> list[cases]] vai dict[str -> count]
    def _normalise_variants(v):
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
    v_counts = _normalise_variants(variants)
    total_cases = sum(v_counts.values()) or 1
    sorted_v = sorted(v_counts.items(), key=lambda kv: -kv[1])
    cum = 0
    tail_variants = set()
    for v, c in sorted_v:
        cum += c
        if cum / total_cases >= (1 - VARIANT_LONG_TAIL_QUANTILE):
            tail_variants.add(v)
    # vienmēr iekļaut count==1 variantus
    tail_variants |= {v for v, c in v_counts.items() if c <= VARIANT_MIN_COUNT}
    n_flag = 0
    for trace in pm4py_log:
        acts = trace_activities(trace)
        if acts in tail_variants:
            case = trace.attributes["concept:name"]
            record(case, "m9_variant_long_tail", 1.0,
                   f"variant count={v_counts.get(acts, 1)}")
            n_flag += 1
    print(f"   Atzīmēts: {n_flag} trasas garajā astē ({len(tail_variants)} variācijas)")
except Exception as e:
    print(f"   !! kļūda: {e}")


# M10 ilguma izslīdeņi
print("\nM10  Ilguma izslīdeņi...")
try:
    durations = (df.groupby("case:concept:name")["time:timestamp"]
                   .agg(lambda s: (s.max() - s.min()).total_seconds()))
    hi = durations.quantile(DURATION_UPPER_QUANTILE)
    lo = durations.quantile(DURATION_LOWER_QUANTILE)
    hi_cases = durations[durations >= hi]
    lo_cases = durations[durations <= lo]
    for case, d in hi_cases.items():
        record(case, "m10_case_duration", d,
               f"ilgums={d:.0f}s (top {(1-DURATION_UPPER_QUANTILE)*100:.0f}%)")
    for case, d in lo_cases.items():
        record(case, "m10_case_duration", -d,
               f"ilgums={d:.0f}s (apakšējie {DURATION_LOWER_QUANTILE*100:.0f}%)")
    print(f"   Atzīmēts: {len(hi_cases) + len(lo_cases)} gadījumi")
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
                # M11 ir žurnāla-globāls signāls; user="" lai user_risk to izlaiž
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
    # pm4py sagaida resursa atribūtu; user -> org:resource
    sna_df = df.rename(columns={"user": "org:resource"}).copy()
    sna_fmt = pm4py.format_dataframe(
        sna_df,
        case_id="case:concept:name",
        activity_key="concept:name",
        timestamp_key="time:timestamp",
    )
    # informatīvs tikai daudzlietotāju gadījumos
    case_resources = sna_df.groupby("case:concept:name")["org:resource"].nunique()
    multi = case_resources[case_resources >= HANDOVER_MIN_USERS].index
    if len(multi) == 0:
        print("   izlaists (nevienā gadījumā nav >= 3 unikālu lietotāju)")
    else:
        sub = sna_fmt[sna_fmt["case:concept:name"].isin(multi)]
        ho = pm4py.discover_handover_of_work_network(sub)
        # ho ir SocialNetwork ietinums; mēģinām tipiskos atribūtus
        edges = getattr(ho, "connections", None) or getattr(ho, "values", None) or {}
        if not edges and isinstance(ho, dict):
            edges = ho
        if edges:
            weights = np.array(list(edges.values()), dtype=float)
            cutoff = np.quantile(weights, HANDOVER_EDGE_QUANTILE) if len(weights) else 0
            rare = [(k, v) for k, v in edges.items() if v <= cutoff]
            for (a, b), w in rare:
                # handover šķautne ir mezglu pāra SNA signāls; user="" lai user_risk to izlaiž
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
    # multi-evidence: paliek ranžējumā tikai ja gan score, gan metožu skaits pāri sliekšņiem
    user_risk_all["passes_threshold"] = (
        (user_risk_all["risk_score"] >= USER_RISK_MIN_SCORE) &
        (user_risk_all["method_count"] >= USER_RISK_MIN_METHODS)
    )
    user_risk = user_risk_all[user_risk_all["passes_threshold"]].copy()
    user_risk = user_risk.drop(columns=["passes_threshold"]).reset_index(drop=True)
else:
    cols = ["user","risk_score","high_count","med_count","low_count","method_types","method_count"]
    user_risk_all = pd.DataFrame(columns=cols + ["passes_threshold"])
    user_risk = pd.DataFrame(columns=cols)

print(f"   Kopā: {len(anomalies_df):,} anomālijas, "
      f"{len(user_risk_all):,} lietotāji ar signāliem "
      f"(no tiem {len(user_risk):,} pāri sliekšņiem "
      f"score>={USER_RISK_MIN_SCORE}, methods>={USER_RISK_MIN_METHODS})")


# HTML pārskats
def esc(x) -> str:
    return html.escape(str(x))

HTML_HEAD = """<!DOCTYPE html>
<html lang="lv"><head><meta charset="utf-8">
<title>Procesu izraces anomāliju pārskats (v2)</title>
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
</style></head><body>
"""

parts = [HTML_HEAD]
parts.append('<h1>Procesu izraces anomāliju pārskats — v2 (Iter3)</h1>')
_m4_label = (f"percentile top-{M4_TOP_PERCENTILE*100:.0f}%"
             if M4_OUTLIER_METHOD == "percentile"
             else f"IQR k={M4_IQR_MULTIPLIER}"
             if M4_OUTLIER_METHOD == "iqr"
             else "binary (>0)")
parts.append('<div class="subtitle">11 procesu izraces metožu kopsavilkums. '
             f'Riska sliekšņi: <code>risk_score &ge; {USER_RISK_MIN_SCORE}</code> '
             f'UN <code>&ge; {USER_RISK_MIN_METHODS}</code> dažādu metožu signāli '
             '(multi-evidence, CERT 2018 Practice 12). '
             f'M4 footprint kalibrācija: <code>{_m4_label}</code> '
             '(outlier-bāzēta, Tukey 1977 / Bezerra &amp; Wainer 2008).</div>')

parts.append('<div class="stats-row">')
parts.append(f'<div class="stat-card"><div class="stat-value">{len(df):,}</div>'
             f'<div class="stat-label">Notikumi</div></div>')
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
                 '<th>AUGSTS</th><th>VID.</th><th>ZEMS</th><th>Metodes</th>')
    parts.append('</tr></thead><tbody>')
    max_risk = user_risk["risk_score"].max() or 1
    for rank, (_, row) in enumerate(user_risk.head(30).iterrows(), 1):
        pct = row["risk_score"] / max_risk * 100
        bar = "#ef4444" if row["high_count"] > 0 else "#f59e0b" if row["med_count"] > 0 else "#22c55e"
        parts.append(f'<tr>')
        parts.append(f'<td>{rank}</td>')
        parts.append(f'<td><strong>{esc(row["user"])}</strong></td>')
        parts.append(f'<td><div class="risk-bar"><div class="risk-fill" '
                     f'style="width:{pct:.0f}%;background:{bar}"></div></div> '
                     f'{int(row["risk_score"])}</td>')
        parts.append(f'<td class="sev-high">{int(row["high_count"])}</td>')
        parts.append(f'<td class="sev-med">{int(row["med_count"])}</td>')
        parts.append(f'<td class="sev-low">{int(row["low_count"])}</td>')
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
        parts.append(f'<div class="subtitle">Rādīti 500 no {len(sdf):,} ierakstiem '
                     f'(pilnais saraksts summary.json).</div>')

parts.append(f'<div class="footer">Analīzes cauruļvads v2: PM4Py + sklearn &middot; '
             f'{len(SEVERITY)} metodes &middot; '
             f'ievades datne: <code>{esc(CSV_FILE.name)}</code></div>')
parts.append('</body></html>')

html_path = OUTPUT_DIR / "anomaly_report_v2.html"
html_path.write_text("".join(parts), encoding="utf-8")
print(f"\nHTML -> {html_path}")


# Mašīnlasāms kopsavilkums (summary.json)
summary = {
    "version": "v2-iter3",
    "input":   str(CSV_FILE),
    "events":  int(len(df)),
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
