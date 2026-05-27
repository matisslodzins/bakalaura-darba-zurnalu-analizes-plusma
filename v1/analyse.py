"""PM4Py procesu izrace un iekšējo draudu noteikšana no notikumu žurnāla."""

import html
import sys
import pandas as pd
import numpy as np
import pm4py
from pathlib import Path
from pm4py.algo.discovery.inductive import algorithm as inductive_miner
from pm4py.algo.conformance.tokenreplay import algorithm as token_replay
from pm4py.visualization.petri_net import visualizer as pn_visualizer
from pm4py.visualization.process_tree import visualizer as pt_visualizer
from pm4py.statistics.traces.generic.log import case_statistics
from pm4py.objects.conversion.log import converter as log_converter

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False
    print("WARNING: plotly not installed -- falling back to CSV output")
    print("  Install with: pip install plotly")

# Konfigurācija
CSV_FILE   = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("event_log.csv")
OUTPUT_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Noteikšanas sliekšņi
WORK_HOUR_START       = 7     # 07:00
WORK_HOUR_END         = 20    # 20:00
FREQUENCY_PERCENTILE  = 0.99  # augšējais 1% = augsta frekvence
OPEN_CLOSE_IMBALANCE  = 50    # openat - close > N
MASS_OP_WINDOW_SEC    = 60    # bīdāmais logs sprādziena noteikšanai
MASS_OP_FILE_THRESH   = 20    # unikāli faili logā = sprādziens
DELETE_PERCENTILE     = 0.99  # augšējais 1% dzēsēju
FAIL_PERCENTILE       = 0.99  # augšējais 1% kļūdu ģeneratoru
MULTI_SHARE_THRESH    = 3     # N+ koplietošanu = laterāla kustība
ZSCORE_THRESHOLD      = 3.0   # lietotāja dienas novirzes slieksnis
CONFORMANCE_THRESHOLD = 0.8   # token replay fitness slieksnis

SEVERITY = {
    "after_hours":        "MEDIUM",
    "weekend_access":     "MEDIUM",
    "high_frequency":     "LOW",
    "unclosed_files":     "LOW",
    "mass_file_burst":    "HIGH",
    "delete_burst":       "HIGH",
    "failed_access_spike":"HIGH",
    "multi_share_lateral":"MEDIUM",
    "dual_ip_session":    "HIGH",
    "zscore_deviation":   "MEDIUM",
    "sensitive_path":     "HIGH",
    "rare_variant":       "LOW",
    "non_conforming":     "MEDIUM",
}


# Datu ielāde
print("Loading event log CSV...")
df = pd.read_csv(CSV_FILE)

# atbalsta gan timestamp, gan start_timestamp kolonnu formātus
rename_map = {
    "case_id":   "case:concept:name",
    "activity":  "concept:name",
}
if "timestamp" in df.columns:
    rename_map["timestamp"] = "time:timestamp"
elif "start_timestamp" in df.columns:
    rename_map["start_timestamp"] = "time:timestamp"
df = df.rename(columns=rename_map)

df["time:timestamp"] = pd.to_datetime(df["time:timestamp"], utc=False, errors="coerce")
df = df.dropna(subset=["time:timestamp"]).sort_values("time:timestamp").reset_index(drop=True)

print(f"   {len(df):,} events | {df['case:concept:name'].nunique()} cases | "
      f"{df['concept:name'].nunique()} activity types")


# Procesu izrace (PM4Py)
print("\nConverting to PM4Py format...")
event_log = pm4py.format_dataframe(
    df,
    case_id="case:concept:name",
    activity_key="concept:name",
    timestamp_key="time:timestamp"
)
pm4py_log = log_converter.apply(event_log)
print(f"   {len(pm4py_log)} traces loaded")

print("\nDiscovering process model (Inductive Miner)...")
process_tree = inductive_miner.apply(pm4py_log)
net, initial_marking, final_marking = pm4py.convert_to_petri_net(process_tree)

gviz = pn_visualizer.apply(net, initial_marking, final_marking)
pn_path = str(OUTPUT_DIR / "petri_net.png")
pn_visualizer.save(gviz, pn_path)
print(f"   Petri Net -> {pn_path}")

pt_gviz = pt_visualizer.apply(process_tree)
pt_path = str(OUTPUT_DIR / "process_tree.png")
pt_visualizer.save(pt_gviz, pt_path)
print(f"   Process Tree -> {pt_path}")


# Variāciju analīze
print("\nVariant analysis...")
variants = case_statistics.get_variant_statistics(pm4py_log)
variants_df = pd.DataFrame(variants).sort_values("count", ascending=False)
variants_df.to_csv(OUTPUT_DIR / "variants.csv", index=False)

total_cases   = sum(v["count"] for v in variants)
top5_count    = variants_df.head(5)["count"].sum()
rare_variants = variants_df[variants_df["count"] == 1]

print(f"   Total variants:  {len(variants_df)}")
print(f"   Top 5 cover:     {top5_count/total_cases*100:.1f}% of all cases")
print(f"   Rare (count=1):  {len(rare_variants)} variants")
print(f"   Saved -> {OUTPUT_DIR / 'variants.csv'}")


# Atbilstības pārbaude
print("\nConformance checking (token replay)...")
replayed = token_replay.apply(pm4py_log, net, initial_marking, final_marking)

fitness_scores = [t["trace_fitness"] for t in replayed]
avg_fitness    = sum(fitness_scores) / len(fitness_scores) if fitness_scores else 0
non_conforming = [t for t in replayed if t["trace_fitness"] < CONFORMANCE_THRESHOLD]

print(f"   Average fitness:       {avg_fitness:.3f}  (1.0 = perfect)")
print(f"   Non-conforming (<{CONFORMANCE_THRESHOLD}): {len(non_conforming)} traces")

if non_conforming:
    nc_cases = [pm4py_log[i].attributes["concept:name"]
                for i, t in enumerate(replayed) if t["trace_fitness"] < CONFORMANCE_THRESHOLD]
    nc_df = pd.DataFrame({
        "case":          nc_cases,
        "trace_fitness": [t["trace_fitness"] for t in non_conforming],
        "missing_tokens":[t["missing_tokens"] for t in non_conforming],
    })
    nc_df.to_csv(OUTPUT_DIR / "non_conforming.csv", index=False)
    print(f"   Saved -> {OUTPUT_DIR / 'non_conforming.csv'}")


# Iekšējo draudu noteikšana
print("\nRunning insider threat detections...")
anomalies = []

df["hour"]    = df["time:timestamp"].dt.hour
df["weekday"] = df["time:timestamp"].dt.dayofweek  # 0=Pr, 6=Sv
df["date"]    = df["time:timestamp"].dt.date


# 5a pēc darba laika
after_hours = df[(df["hour"] < WORK_HOUR_START) | (df["hour"] > WORK_HOUR_END)]
if not after_hours.empty:
    ah = after_hours.groupby("user").agg(
        events=("user", "size"),
        distinct_days=("date", "nunique"),
        earliest=("time:timestamp", "min"),
        latest=("time:timestamp", "max"),
    ).reset_index()
    ah["anomaly"]  = "after_hours"
    ah["severity"] = SEVERITY["after_hours"]
    ah["detail"]   = ah.apply(lambda r: f"{r['events']} notikumi {r['distinct_days']} dienās", axis=1)
    anomalies.append(ah[["user", "events", "anomaly", "severity", "detail"]])
    print(f"   After-hours access: {len(after_hours):,} events, {ah['user'].nunique()} users")


# 5b brīvdienu piekļuve
weekend = df[df["weekday"] >= 5]
if not weekend.empty:
    wk = weekend.groupby("user").agg(
        events=("user", "size"),
        distinct_days=("date", "nunique"),
    ).reset_index()
    wk["anomaly"]  = "weekend_access"
    wk["severity"] = SEVERITY["weekend_access"]
    wk["detail"]   = wk.apply(lambda r: f"{r['events']} notikumi {r['distinct_days']} brīvdienās", axis=1)
    anomalies.append(wk[["user", "events", "anomaly", "severity", "detail"]])
    print(f"   Weekend access: {len(weekend):,} events, {wk['user'].nunique()} users")


# 5c augstas frekvences lietotāji (augšējais 1%)
user_counts = df.groupby("user").size()
freq_threshold = user_counts.quantile(FREQUENCY_PERCENTILE)
heavy = user_counts[user_counts > freq_threshold].reset_index()
heavy.columns = ["user", "events"]
heavy["anomaly"]  = "high_frequency"
heavy["severity"] = SEVERITY["high_frequency"]
heavy["detail"]   = heavy["events"].apply(lambda e: f"{e:,} notikumi (slieksnis: {freq_threshold:,.0f})")
anomalies.append(heavy[["user", "events", "anomaly", "severity", "detail"]])
print(f"   High-frequency users (top 1%): {len(heavy)} (threshold: >{freq_threshold:,.0f})")


# 5d neaizvērti failu deskriptori
user_oc = df[df["concept:name"].isin(["openat", "close"])]\
    .groupby(["user", "concept:name"]).size().unstack(fill_value=0)
if "openat" in user_oc.columns and "close" in user_oc.columns:
    user_oc["imbalance"] = user_oc["openat"] - user_oc["close"]
    leak = user_oc[user_oc["imbalance"] > OPEN_CLOSE_IMBALANCE].reset_index()
    leak["events"]   = leak["imbalance"]
    leak["anomaly"]  = "unclosed_files"
    leak["severity"] = SEVERITY["unclosed_files"]
    leak["detail"]   = leak["imbalance"].apply(lambda i: f"{i} vairāk atvēršanu nekā aizvēršanu")
    anomalies.append(leak[["user", "events", "anomaly", "severity", "detail"]])
    print(f"   Unclosed file handles: {len(leak)} users")


# 5e masveida failu operāciju sprādzieni
print("   Checking mass file operation bursts...")
create_events = df[df["concept:name"].isin(["create_file", "openat"])]\
    .sort_values(["user", "time:timestamp"])
mass_flagged = []
for user, grp in create_events.groupby("user"):
    if len(grp) < MASS_OP_FILE_THRESH:
        continue
    ts = grp["time:timestamp"].values
    cases = grp["case:concept:name"].values
    window_start = 0
    for window_end in range(len(ts)):
        while (ts[window_end] - ts[window_start]) / np.timedelta64(1, "s") > MASS_OP_WINDOW_SEC:
            window_start += 1
        unique_in_window = len(set(cases[window_start:window_end + 1]))
        if unique_in_window >= MASS_OP_FILE_THRESH:
            mass_flagged.append({
                "user": user,
                "events": unique_in_window,
                "anomaly": "mass_file_burst",
                "severity": SEVERITY["mass_file_burst"],
                "detail": f"{unique_in_window} unikāli faili {MASS_OP_WINDOW_SEC}s logā",
            })
            break
if mass_flagged:
    anomalies.append(pd.DataFrame(mass_flagged))
    print(f"   Mass file bursts: {len(mass_flagged)} users")
else:
    print(f"   Mass file bursts: none detected")


# 5f dzēšanas sprādzieni
deletes = df[df["concept:name"] == "unlinkat"]
if not deletes.empty:
    del_counts = deletes.groupby("user").size()
    del_thresh = del_counts.quantile(DELETE_PERCENTILE) if len(del_counts) > 10 else del_counts.max()
    del_heavy  = del_counts[del_counts > del_thresh].reset_index()
    del_heavy.columns = ["user", "events"]
    if not del_heavy.empty:
        del_heavy["anomaly"]  = "delete_burst"
        del_heavy["severity"] = SEVERITY["delete_burst"]
        del_heavy["detail"]   = del_heavy["events"].apply(
            lambda e: f"{e} dzēšanas (slieksnis: {del_thresh:.0f})")
        anomalies.append(del_heavy[["user", "events", "anomaly", "severity", "detail"]])
        print(f"   Delete-heavy users: {len(del_heavy)} (threshold: >{del_thresh:.0f})")


# 5g neveiksmīgu piekļuvju kāpumi
if "result" in df.columns:
    failures = df[df["result"].str.lower().isin(["fail", "failure", "denied"])]
    if not failures.empty:
        fail_counts = failures.groupby("user").size()
        fail_thresh = fail_counts.quantile(FAIL_PERCENTILE) if len(fail_counts) > 10 else fail_counts.max()
        fail_heavy  = fail_counts[fail_counts > fail_thresh].reset_index()
        fail_heavy.columns = ["user", "events"]
        if not fail_heavy.empty:
            fail_heavy["anomaly"]  = "failed_access_spike"
            fail_heavy["severity"] = SEVERITY["failed_access_spike"]
            fail_heavy["detail"]   = fail_heavy["events"].apply(
                lambda e: f"{e} neveiksmīgas operācijas (slieksnis: {fail_thresh:.0f})")
            anomalies.append(fail_heavy[["user", "events", "anomaly", "severity", "detail"]])
            print(f"   Failed access spikes: {len(fail_heavy)} users")


# 5h laterāla kustība pa koplietošanām
if "share" in df.columns:
    share_counts = df.groupby("user")["share"].nunique()
    effective_thresh = max(MULTI_SHARE_THRESH, share_counts.quantile(0.95))
    lateral = share_counts[share_counts >= effective_thresh].reset_index()
    lateral.columns = ["user", "events"]
    if not lateral.empty:
        lateral["anomaly"]  = "multi_share_lateral"
        lateral["severity"] = SEVERITY["multi_share_lateral"]
        lateral["detail"]   = lateral["events"].apply(
            lambda s: f"piekļuva {s} dažādām koplietošanām")
        anomalies.append(lateral[["user", "events", "anomaly", "severity", "detail"]])
        print(f"   Multi-share access: {len(lateral)} users (>={effective_thresh:.0f} shares)")


# 5i piekļuve no vairākām IP vienlaikus
if "ip" in df.columns:
    daily_ips = df.groupby(["user", "date"])["ip"].nunique().reset_index(name="ip_count")
    dual_ip = daily_ips[daily_ips["ip_count"] >= 2]
    if not dual_ip.empty:
        dual_summary = dual_ip.groupby("user").agg(
            events=("ip_count", "max"),
            days=("date", "nunique"),
        ).reset_index()
        dual_summary["anomaly"]  = "dual_ip_session"
        dual_summary["severity"] = SEVERITY["dual_ip_session"]
        dual_summary["detail"]   = dual_summary.apply(
            lambda r: f"maks. {r['events']} IP/dienā {r['days']} dienās", axis=1)
        anomalies.append(dual_summary[["user", "events", "anomaly", "severity", "detail"]])
        print(f"   Dual-IP sessions: {len(dual_summary)} users")


# 5j lietotāja dienas aktivitātes z-vērtības novirze
daily_counts = df.groupby(["user", "date"]).size().reset_index(name="daily_events")
user_stats = daily_counts.groupby("user")["daily_events"].agg(["mean", "std", "count"])
# tikai lietotājiem ar pietiekamu vēsturi (5+ dienas)
user_stats = user_stats[user_stats["count"] >= 5]
zscore_flags = []
for user, stats in user_stats.iterrows():
    if pd.isna(stats["std"]) or stats["std"] < 1e-6:
        continue
    user_days = daily_counts[daily_counts["user"] == user]
    user_days = user_days.copy()
    user_days["zscore"] = (user_days["daily_events"] - stats["mean"]) / stats["std"]
    outlier_days = user_days[user_days["zscore"].abs() > ZSCORE_THRESHOLD]
    if not outlier_days.empty:
        worst = outlier_days.loc[outlier_days["zscore"].abs().idxmax()]
        zscore_flags.append({
            "user": user,
            "events": int(worst["daily_events"]),
            "anomaly": "zscore_deviation",
            "severity": SEVERITY["zscore_deviation"],
            "detail": (f"z={worst['zscore']:.1f} datumā {worst['date']} "
                       f"({int(worst['daily_events'])} notikumi, vidēji={stats['mean']:.0f})"),
        })
if zscore_flags:
    anomalies.append(pd.DataFrame(zscore_flags))
    print(f"   Z-score deviations: {len(zscore_flags)} users")


# 5k piekļuve sensitīviem ceļiem
SENSITIVE_PATTERNS = [
    "password", "passwd", "credential", "secret", "private",
    ".ssh", ".gnupg", ".key", ".pem", ".pfx",
    "backup", "config", "shadow", "htpasswd",
    "salary", "payroll", "confidential",
]
case_col = "case:concept:name"
if case_col in df.columns:
    path_lower = df[case_col].str.lower()
    sensitive_mask = pd.Series(False, index=df.index)
    for pattern in SENSITIVE_PATTERNS:
        sensitive_mask |= path_lower.str.contains(pattern, na=False)
    sensitive = df[sensitive_mask]
    if not sensitive.empty:
        sens_summary = sensitive.groupby("user").agg(
            events=("user", "size"),
            paths=(case_col, lambda x: ", ".join(x.unique()[:3])),
        ).reset_index()
        sens_summary["anomaly"]  = "sensitive_path"
        sens_summary["severity"] = SEVERITY["sensitive_path"]
        sens_summary["detail"]   = sens_summary.apply(
            lambda r: f"{r['events']} notikumi ceļos: {r['paths'][:80]}", axis=1)
        anomalies.append(sens_summary[["user", "events", "anomaly", "severity", "detail"]])
        print(f"   Sensitive path access: {len(sens_summary)} users, {len(sensitive)} events")


# 5l retu variāciju lietotāji
# pm4py variant lauks ir aktivitāšu nosaukumu kortežs; normalizē uz kortežu
def _normalise_variant(v):
    if isinstance(v, tuple):
        return v
    if isinstance(v, list):
        return tuple(v)
    if isinstance(v, str):
        return tuple(v.split(","))
    return tuple(v) if v else ()

rare_variant_set = {_normalise_variant(row.get("variant")) for _, row in rare_variants.iterrows()}
rare_users = set()
for trace in pm4py_log:
    acts = tuple(e["concept:name"] for e in trace)
    if acts in rare_variant_set:
        rare_users.add(trace.attributes["concept:name"])
if rare_users:
    rv_df = pd.DataFrame({
        "user": list(rare_users),
        "events": [1] * len(rare_users),
        "anomaly": "rare_variant",
        "severity": SEVERITY["rare_variant"],
        "detail": "unikāla procesa variācija (skaits=1)",
    })
    anomalies.append(rv_df)
    print(f"   Rare variant users: {len(rare_users)}")


# 5m neatbilstošas trases
if non_conforming:
    nc_users = {}
    for i, t in enumerate(replayed):
        if t["trace_fitness"] < CONFORMANCE_THRESHOLD:
            case_name = pm4py_log[i].attributes["concept:name"]
            case_rows = df[df["case:concept:name"] == case_name]
            if not case_rows.empty and "user" in case_rows.columns:
                user = case_rows["user"].iloc[0]
                if user not in nc_users or t["trace_fitness"] < nc_users[user]["fitness"]:
                    nc_users[user] = {"fitness": t["trace_fitness"], "missing": t["missing_tokens"]}

    if nc_users:
        nc_anom = pd.DataFrame([
            {
                "user": u,
                "events": int(d["missing"]),
                "anomaly": "non_conforming",
                "severity": SEVERITY["non_conforming"],
                "detail": f"atbilstība={d['fitness']:.3f}, {d['missing']} trūkstošas zīmes",
            }
            for u, d in nc_users.items()
        ])
        anomalies.append(nc_anom)
        print(f"   Non-conforming users: {len(nc_users)}")


# Anomāliju apvienošana
if anomalies:
    all_anomalies = pd.concat(anomalies, ignore_index=True)
else:
    all_anomalies = pd.DataFrame(columns=["user", "events", "anomaly", "severity", "detail"])

severity_weight = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}
all_anomalies["weight"] = all_anomalies["severity"].map(severity_weight)
user_risk = all_anomalies.groupby("user").agg(
    total_flags=("anomaly", "size"),
    risk_score=("weight", "sum"),
    high_count=("severity", lambda s: (s == "HIGH").sum()),
    med_count=("severity", lambda s: (s == "MEDIUM").sum()),
    low_count=("severity", lambda s: (s == "LOW").sum()),
    anomaly_types=("anomaly", lambda a: ", ".join(sorted(a.unique()))),
).sort_values("risk_score", ascending=False).reset_index()

all_anomalies.to_csv(OUTPUT_DIR / "anomalies.csv", index=False)
user_risk.to_csv(OUTPUT_DIR / "user_risk_scores.csv", index=False)


# HTML pārskats (Plotly)
if HAS_PLOTLY and not all_anomalies.empty:
    print("\nGenerating interactive anomaly dashboard...")

    html_parts = []
    html_parts.append("""<!DOCTYPE html>
<html lang="lv">
<head>
<meta charset="utf-8">
<title>Iekšējo draudu analīzes atskaite</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body {
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    background: #0a0e17;
    color: #c8cdd5;
    padding: 32px;
    line-height: 1.6;
  }
  h1 { color: #e2e6ed; font-size: 28px; margin-bottom: 8px; }
  h2 {
    color: #e2e6ed; font-size: 20px; margin: 40px 0 16px;
    padding-bottom: 8px; border-bottom: 1px solid #1e2a3a;
  }
  .subtitle { color: #6b7a8d; font-size: 14px; margin-bottom: 32px; }
  .stats-row {
    display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 32px;
  }
  .stat-card {
    background: #111827; border: 1px solid #1e2a3a; border-radius: 8px;
    padding: 20px 24px; min-width: 180px; flex: 1;
  }
  .stat-value { font-size: 32px; font-weight: 700; color: #e2e6ed; }
  .stat-label { font-size: 13px; color: #6b7a8d; margin-top: 4px; }
  .stat-card.high .stat-value { color: #ef4444; }
  .stat-card.med  .stat-value { color: #f59e0b; }
  .stat-card.low  .stat-value { color: #22c55e; }
  table {
    width: 100%; border-collapse: collapse; margin: 16px 0;
    background: #111827; border-radius: 8px; overflow: hidden;
  }
  th {
    background: #1a2332; color: #94a3b8; font-size: 12px;
    text-transform: uppercase; letter-spacing: 0.5px;
    padding: 12px 16px; text-align: left; font-weight: 600;
  }
  td { padding: 10px 16px; border-top: 1px solid #1e2a3a; font-size: 14px; }
  tr:hover td { background: #1a2332; }
  .sev-high { color: #ef4444; font-weight: 600; }
  .sev-med  { color: #f59e0b; font-weight: 600; }
  .sev-low  { color: #22c55e; }
  .risk-bar {
    display: inline-block; height: 8px; border-radius: 4px;
    background: #1e2a3a; min-width: 100px; position: relative;
  }
  .risk-fill {
    height: 100%; border-radius: 4px; position: absolute; left: 0; top: 0;
  }
  .chart-container {
    background: #111827; border: 1px solid #1e2a3a; border-radius: 8px;
    padding: 16px; margin: 16px 0;
  }
  .two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 900px) { .two-col { grid-template-columns: 1fr; } }
  .footer {
    margin-top: 48px; padding-top: 16px; border-top: 1px solid #1e2a3a;
    color: #4a5568; font-size: 12px;
  }
</style>
</head>
<body>
<h1>Iekšējo draudu analīzes atskaite</h1>
<p class="subtitle">Ģenerēts no Samba VFS full_audit žurnālfailiem &middot; PM4Py procesu izrace + statistiskā anomāliju noteikšana</p>
""")

    total_flags = len(all_anomalies)
    high_flags  = (all_anomalies["severity"] == "HIGH").sum()
    med_flags   = (all_anomalies["severity"] == "MEDIUM").sum()
    low_flags   = (all_anomalies["severity"] == "LOW").sum()
    unique_users_flagged = all_anomalies["user"].nunique()

    html_parts.append(f"""
<div class="stats-row">
  <div class="stat-card"><div class="stat-value">{len(df):,}</div><div class="stat-label">Kopējie notikumi</div></div>
  <div class="stat-card"><div class="stat-value">{unique_users_flagged}</div><div class="stat-label">Atzīmētie lietotāji</div></div>
  <div class="stat-card high"><div class="stat-value">{high_flags}</div><div class="stat-label">Augsta smaguma pakāpe</div></div>
  <div class="stat-card med"><div class="stat-value">{med_flags}</div><div class="stat-label">Vidēja smaguma pakāpe</div></div>
  <div class="stat-card low"><div class="stat-value">{low_flags}</div><div class="stat-label">Zema smaguma pakāpe</div></div>
</div>
""")

    html_parts.append('<h2>Lietotāju riska ranžējums</h2>')
    html_parts.append('<table><thead><tr>')
    html_parts.append('<th>Vieta</th><th>Lietotājs</th><th>Riska punkti</th>')
    html_parts.append('<th>AUGSTS</th><th>VID.</th><th>ZEMS</th><th>Anomāliju veidi</th>')
    html_parts.append('</tr></thead><tbody>')
    max_risk = user_risk["risk_score"].max() if len(user_risk) > 0 else 1
    for rank, (_, row) in enumerate(user_risk.head(30).iterrows(), 1):
        pct = row["risk_score"] / max_risk * 100
        bar_color = "#ef4444" if row["high_count"] > 0 else "#f59e0b" if row["med_count"] > 0 else "#22c55e"
        user_esc = html.escape(str(row["user"]))
        types_esc = html.escape(str(row["anomaly_types"]))
        html_parts.append(f'<tr>')
        html_parts.append(f'<td>{rank}</td>')
        html_parts.append(f'<td><strong>{user_esc}</strong></td>')
        html_parts.append(f'<td><div class="risk-bar"><div class="risk-fill" style="width:{pct:.0f}%;background:{bar_color}"></div></div> {row["risk_score"]}</td>')
        html_parts.append(f'<td class="sev-high">{row["high_count"]}</td>')
        html_parts.append(f'<td class="sev-med">{row["med_count"]}</td>')
        html_parts.append(f'<td class="sev-low">{row["low_count"]}</td>')
        html_parts.append(f'<td style="font-size:12px;color:#6b7a8d">{types_esc}</td>')
        html_parts.append(f'</tr>')
    html_parts.append('</tbody></table>')

    html_parts.append('<h2>Anomāliju sadalījums</h2>')
    html_parts.append('<div class="two-col">')

    type_counts = all_anomalies.groupby(["anomaly", "severity"]).size().reset_index(name="count")
    type_counts = type_counts.sort_values("count", ascending=True)
    color_map = {"HIGH": "#ef4444", "MEDIUM": "#f59e0b", "LOW": "#22c55e"}
    fig_types = go.Figure()
    fig_types.add_trace(go.Bar(
        y=type_counts["anomaly"],
        x=type_counts["count"],
        orientation="h",
        marker_color=[color_map.get(s, "#6b7a8d") for s in type_counts["severity"]],
        text=type_counts["count"],
        textposition="outside",
    ))
    fig_types.update_layout(
        height=400, margin=dict(l=0, r=40, t=10, b=0),
        paper_bgcolor="#111827", plot_bgcolor="#111827",
        font=dict(color="#c8cdd5", size=12),
        xaxis=dict(gridcolor="#1e2a3a", title="Skaits"),
        yaxis=dict(gridcolor="#1e2a3a"),
    )
    html_parts.append('<div class="chart-container">')
    html_parts.append(fig_types.to_html(full_html=False, include_plotlyjs=True))
    html_parts.append('</div>')

    sev_counts = all_anomalies["severity"].value_counts()
    fig_sev = go.Figure(go.Pie(
        labels=sev_counts.index,
        values=sev_counts.values,
        marker=dict(colors=[color_map.get(s, "#6b7a8d") for s in sev_counts.index]),
        hole=0.5,
        textinfo="label+value",
    ))
    fig_sev.update_layout(
        height=400, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="#111827", plot_bgcolor="#111827",
        font=dict(color="#c8cdd5", size=12),
        showlegend=False,
    )
    html_parts.append('<div class="chart-container">')
    html_parts.append(fig_sev.to_html(full_html=False, include_plotlyjs=False))
    html_parts.append('</div>')
    html_parts.append('</div>')

    html_parts.append('<h2>Lietotāju aktivitātes siltumkarte (dienas stundas)</h2>')
    top_users = user_risk.head(15)["user"].tolist()
    heatmap_data = df[df["user"].isin(top_users)].groupby(["user", "hour"]).size().unstack(fill_value=0)
    # nodrošina visas 24 stundas
    for h in range(24):
        if h not in heatmap_data.columns:
            heatmap_data[h] = 0
    heatmap_data = heatmap_data[sorted(heatmap_data.columns)]

    fig_heat = go.Figure(go.Heatmap(
        z=heatmap_data.values,
        x=[f"{h:02d}:00" for h in heatmap_data.columns],
        y=heatmap_data.index.tolist(),
        colorscale=[[0, "#0a0e17"], [0.3, "#1e3a5f"], [0.6, "#f59e0b"], [1, "#ef4444"]],
        hovertemplate="Lietotājs: %{y}<br>Stunda: %{x}<br>Notikumi: %{z}<extra></extra>",
    ))
    fig_heat.update_layout(
        height=max(300, len(top_users) * 30 + 100),
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="#111827", plot_bgcolor="#111827",
        font=dict(color="#c8cdd5", size=12),
        xaxis=dict(title="Dienas stunda", gridcolor="#1e2a3a"),
        yaxis=dict(gridcolor="#1e2a3a"),
    )
    html_parts.append('<div class="chart-container">')
    html_parts.append(fig_heat.to_html(full_html=False, include_plotlyjs=False))
    html_parts.append('</div>')

    html_parts.append('<h2>Ikdienas notikumu apjoms</h2>')
    daily_vol = df.groupby("date").size().reset_index(name="events")
    daily_vol["date"] = pd.to_datetime(daily_vol["date"])
    fig_daily = go.Figure()
    fig_daily.add_trace(go.Scatter(
        x=daily_vol["date"], y=daily_vol["events"],
        mode="lines+markers", line=dict(color="#3b82f6", width=2),
        marker=dict(size=4), fill="tozeroy",
        fillcolor="rgba(59,130,246,0.1)",
    ))
    weekend_vol = daily_vol[daily_vol["date"].dt.dayofweek >= 5]
    if not weekend_vol.empty:
        fig_daily.add_trace(go.Scatter(
            x=weekend_vol["date"], y=weekend_vol["events"],
            mode="markers", marker=dict(color="#f59e0b", size=8, symbol="diamond"),
            name="Brīvdienas",
        ))
    fig_daily.update_layout(
        height=350, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="#111827", plot_bgcolor="#111827",
        font=dict(color="#c8cdd5", size=12),
        xaxis=dict(gridcolor="#1e2a3a", title="Datums"),
        yaxis=dict(gridcolor="#1e2a3a", title="Notikumi"),
        showlegend=True, legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    html_parts.append('<div class="chart-container">')
    html_parts.append(fig_daily.to_html(full_html=False, include_plotlyjs=False))
    html_parts.append('</div>')

    html_parts.append('<h2>Visas konstatētās anomālijas</h2>')
    html_parts.append('<table><thead><tr>')
    html_parts.append('<th>Lietotājs</th><th>Anomālija</th><th>Smagums</th><th>Notikumi</th><th>Detaļas</th>')
    html_parts.append('</tr></thead><tbody>')
    sorted_anomalies = all_anomalies.sort_values(
        ["severity", "events"],
        key=lambda col: col.map({"HIGH": 0, "MEDIUM": 1, "LOW": 2}) if col.name == "severity" else -col,
        ascending=True,
    )
    for _, row in sorted_anomalies.iterrows():
        sev_class = {"HIGH": "sev-high", "MEDIUM": "sev-med", "LOW": "sev-low"}.get(row["severity"], "")
        user_esc = html.escape(str(row["user"]))
        anomaly_esc = html.escape(str(row["anomaly"]))
        severity_esc = html.escape(str(row["severity"]))
        detail_esc = html.escape(str(row.get("detail", "")))
        html_parts.append(f'<tr>')
        html_parts.append(f'<td><strong>{user_esc}</strong></td>')
        html_parts.append(f'<td>{anomaly_esc}</td>')
        html_parts.append(f'<td class="{sev_class}">{severity_esc}</td>')
        html_parts.append(f'<td>{row["events"]:,}</td>')
        html_parts.append(f'<td style="font-size:12px;color:#6b7a8d">{detail_esc}</td>')
        html_parts.append(f'</tr>')
    html_parts.append('</tbody></table>')

    html_parts.append('<h2>Procesu izraces kopsavilkums</h2>')
    html_parts.append(f"""
<div class="stats-row">
  <div class="stat-card"><div class="stat-value">{total_cases:,}</div><div class="stat-label">Kopējie gadījumi</div></div>
  <div class="stat-card"><div class="stat-value">{len(variants_df):,}</div><div class="stat-label">Unikālas variācijas</div></div>
  <div class="stat-card"><div class="stat-value">{avg_fitness:.3f}</div><div class="stat-label">Vidējā atbilstība</div></div>
  <div class="stat-card"><div class="stat-value">{len(non_conforming):,}</div><div class="stat-label">Neatbilstoši</div></div>
  <div class="stat-card"><div class="stat-value">{len(rare_variants):,}</div><div class="stat-label">Retas variācijas</div></div>
</div>
""")

    html_parts.append(f"""
<div class="footer">
  Analīzes cauruļvads: PM4Py (Inductive Miner + token replay) &middot;
  {len(SEVERITY)} noteikšanas metodes &middot;
  Sliekšņi: darba stundas {WORK_HOUR_START:02d}:00-{WORK_HOUR_END:02d}:00,
  z-vērtība &gt; {ZSCORE_THRESHOLD},
  izplūdes logs {MASS_OP_WINDOW_SEC}s/{MASS_OP_FILE_THRESH} faili
</div>
</body></html>""")

    report_path = OUTPUT_DIR / "anomaly_report.html"
    report_path.write_text("\n".join(html_parts), encoding="utf-8")
    print(f"   Dashboard -> {report_path}")

elif not HAS_PLOTLY:
    print("\n   Skipping HTML dashboard (plotly not installed)")
    print("   CSV anomaly output saved to anomalies.csv")


# Konsoles kopsavilkums
print("\n" + "=" * 60)
print("  SUMMARY")
print("=" * 60)
print(f"  Events parsed:          {len(df):>10,}")
print(f"  Unique cases:           {total_cases:>10,}")
print(f"  Activity types:         {df['concept:name'].nunique():>10,}")
print(f"  Process variants:       {len(variants_df):>10,}")
print(f"  Avg conformance:        {avg_fitness:>10.3f}")
print(f"  Non-conforming traces:  {len(non_conforming):>10,}")
print(f"  ────────────────────────────────────")
print(f"  Total anomaly flags:    {len(all_anomalies):>10,}")
print(f"    HIGH severity:        {(all_anomalies['severity'] == 'HIGH').sum():>10,}")
print(f"    MEDIUM severity:      {(all_anomalies['severity'] == 'MEDIUM').sum():>10,}")
print(f"    LOW severity:         {(all_anomalies['severity'] == 'LOW').sum():>10,}")
print(f"  Users flagged:          {all_anomalies['user'].nunique():>10,}")
if len(user_risk) > 0:
    top = user_risk.iloc[0]
    print(f"  Highest risk user:      {top['user']} (score: {top['risk_score']})")
print("=" * 60)
print(f"\nAll results saved to: ./{OUTPUT_DIR}/")
print("   anomaly_report.html   <- interactive dashboard")
print("   anomalies.csv         <- raw anomaly records")
print("   user_risk_scores.csv  <- per-user risk ranking")
print("   petri_net.png         <- discovered process model")
print("   process_tree.png      <- process tree")
print("   variants.csv          <- all process variants")
print("   non_conforming.csv    <- low-fitness traces")
