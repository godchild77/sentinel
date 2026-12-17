"""Incident correlation: turn many alerts into a few incidents an analyst can read.

Problem: a detector can raise tens of thousands of alerts, and most of them are the same
event seen many times (a port scan is thousands of tiny flows). Nobody can read that.
Solution (deliberately simple and explainable): alerts from the SAME SOURCE IP that arrive
close together in time belong to one incident.

    sort each source's alerts by time
    start a NEW incident when the gap to the previous alert is longer than gap_seconds

Then describe each incident with plain statistics (how many alerts, how many different target
hosts and ports, how long) and give it a pattern name and a severity using fixed rules.

Honest limits (also written in ARCHITECTURE.md):
  * Pattern names are rule-of-thumb LABELS FOR READING, not detections. The detector only says
    "attack or not"; it does not know which attack. The thresholds are guesses and are
    configurable.
  * Grouping by source IP can merge unrelated activity behind one shared address (NAT) and
    split one attacker who rotates addresses.
  * Nothing here uses the ground-truth label. Labels appear only in evaluate_incidents,
    which exists to measure the grouping on benchmark data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PATTERNS = ("isolated", "host-sweep-like", "port-scan-like", "repeated-single-target", "mixed")


@dataclass(frozen=True)
class CorrelationConfig:
    gap_seconds: float = 300.0     # silence longer than this starts a new incident
    min_alerts: int = 3            # fewer alerts than this = "isolated"
    sweep_min_dst_ips: int = 10    # many different target hosts
    scan_min_dst_ports: int = 10   # many different target ports
    repeat_min_alerts: int = 20    # many alerts ...
    repeat_min_top_share: float = 0.8  # ... mostly aimed at one host:port
    high_alerts: int = 50          # this many alerts is high severity on size alone
    campaign_gap_seconds: float = 300.0   # slack when deciding two incidents overlap in time
    link_shared_target: bool = True
    link_reverse_direction: bool = True


def assign_incidents(alerts: pd.DataFrame, cfg: CorrelationConfig | None = None) -> pd.DataFrame:
    """Add an `incident_key` column (0, 1, 2, ...). Rows without src_ip or ts get -1.

    Needs columns: src_ip, ts. Returns a copy sorted by (src_ip, ts).
    """
    cfg = cfg or CorrelationConfig()
    df = alerts.copy()
    usable = df["src_ip"].notna() & df["ts"].notna()
    good = df[usable].sort_values(["src_ip", "ts"], kind="stable")
    new_group = (good["src_ip"] != good["src_ip"].shift()) | (
        (good["ts"] - good["ts"].shift()).dt.total_seconds() > cfg.gap_seconds
    )
    good = good.assign(incident_key=new_group.cumsum() - 1)
    bad = df[~usable].assign(incident_key=-1)
    return pd.concat([good, bad]).reset_index(drop=True)


def _pattern(n: int, ips: int, ports: int, top_share: float, cfg: CorrelationConfig) -> str:
    if n < cfg.min_alerts:
        return "isolated"
    if ips >= cfg.sweep_min_dst_ips:
        return "host-sweep-like"
    if ports >= cfg.scan_min_dst_ports:
        return "port-scan-like"
    if n >= cfg.repeat_min_alerts and top_share >= cfg.repeat_min_top_share:
        return "repeated-single-target"
    return "mixed"


def _severity(n: int, pattern: str, cfg: CorrelationConfig) -> str:
    if pattern in ("host-sweep-like", "port-scan-like") or n >= cfg.high_alerts:
        return "high"
    if n >= cfg.min_alerts:
        return "medium"
    return "low"


def summarize_incidents(keyed: pd.DataFrame, cfg: CorrelationConfig | None = None) -> pd.DataFrame:
    """One row per incident_key >= 0. Needs: incident_key, src_ip, ts, dst_ip, dst_port, score."""
    cfg = cfg or CorrelationConfig()
    rows = []
    for key, g in keyed[keyed["incident_key"] >= 0].groupby("incident_key", sort=True):
        n = len(g)
        target = g["dst_ip"].astype(str) + ":" + g["dst_port"].astype("Int64").astype(str)
        top_target = target.value_counts()
        top_share = float(top_target.iloc[0] / n)
        ips = int(g["dst_ip"].nunique())
        ports = int(g["dst_port"].nunique())
        pattern = _pattern(n, ips, ports, top_share, cfg)
        first, last = g["ts"].min(), g["ts"].max()
        duration = float((last - first).total_seconds())
        src = str(g["src_ip"].iloc[0])
        rows.append({
            "incident_key": int(key),
            "src_ip": src,
            "first_seen": first,
            "last_seen": last,
            "duration_s": duration,
            "alert_count": n,
            "distinct_dst_ips": ips,
            "distinct_dst_ports": ports,
            "max_score": float(g["score"].max()),
            "mean_score": float(g["score"].mean()),
            "top_target": str(top_target.index[0]),
            "top_target_share": round(top_share, 3),
            "pattern": pattern,
            "severity": _severity(n, pattern, cfg),
            "summary": (
                f"{n} alert(s) from {src} over {duration:.0f}s aimed at {ips} host(s) and "
                f"{ports} port(s); most common target {top_target.index[0]}; "
                f"pattern: {pattern}; strongest score {g['score'].max():.3f}"
            ),
        })
    return pd.DataFrame(rows)


def evaluate_incidents(keyed: pd.DataFrame, incidents: pd.DataFrame,
                       cfg: CorrelationConfig | None = None) -> dict:
    """Measure the grouping on BENCHMARK data. Needs is_attack (and true_label) on the alerts.

    purity   = share of an incident's alerts that are real attacks
    Reported: how much smaller the reading list got, how many incidents are made only of false
    alarms, how many are almost entirely real attacks, and what each pattern name actually
    contains. Uses labels, so it is an evaluation, never part of the live system.
    """
    cfg = cfg or CorrelationConfig()
    grouped = keyed[keyed["incident_key"] >= 0]
    n_alerts = len(keyed)
    out: dict = {
        "alerts": int(n_alerts),
        "alerts_without_source_or_time": int((keyed["incident_key"] < 0).sum()),
        "incidents": int(len(incidents)),
        "alerts_per_incident": round(len(grouped) / max(len(incidents), 1), 2),
    }
    if incidents.empty or "is_attack" not in keyed or keyed["is_attack"].isna().all():
        return out
    purity = grouped.groupby("incident_key")["is_attack"].mean()
    out |= {
        "incidents_all_false_alarms": int((purity == 0).sum()),
        "incidents_at_least_90pct_real_attack": int((purity >= 0.9).sum()),
        "incidents_mixed": int(((purity > 0) & (purity < 0.9)).sum()),
        "false_alarm_alerts": int((~grouped["is_attack"].astype(bool)).sum()),
        "real_attack_alerts": int(grouped["is_attack"].astype(bool).sum()),
    }
    inc = incidents.set_index("incident_key")
    by_pattern = {}
    for pattern, keys in inc.groupby("pattern").groups.items():
        rows = grouped[grouped["incident_key"].isin(list(keys))]
        counts = rows["true_label"].value_counts().head(5).to_dict() if "true_label" in rows else {}
        by_pattern[pattern] = {
            "incidents": int(len(keys)),
            "alerts": int(len(rows)),
            "real_attack_share": round(float(rows["is_attack"].astype(bool).mean()), 4),
            "top_true_labels": {str(k): int(v) for k, v in counts.items()},
        }
    out["by_pattern"] = by_pattern
    big = incidents[incidents["alert_count"] >= cfg.min_alerts]["incident_key"]
    in_big = grouped[grouped["incident_key"].isin(big)]
    real = grouped[grouped["is_attack"].astype(bool)]
    out["real_attack_alerts_in_incidents_of_min_size_or_more"] = (
        round(float(np.isin(real["incident_key"], big).mean()), 4) if len(real) else None
    )
    out["alerts_in_incidents_of_min_size_or_more"] = int(len(in_big))
    return out


# ---- Phase 4b: campaigns (linking related incidents) -----------------------------------------
# Problem found in EXP-012b: grouping by SOURCE only split one botnet into six incidents (five
# internal hosts each talking to the same outside address, plus that address scanning them back).
# A campaign joins incidents that are clearly part of the same activity. Two link rules, both
# simple enough to explain to an analyst:
#
#   shared-target       two incidents from DIFFERENT sources hit the same host:port with time
#                       windows that overlap (allowing campaign_gap_seconds of slack)
#   reverse-direction   incident A's source address is a TARGET in incident B, at overlapping
#                       times (A talks to B's hosts while B's hosts talk to A)
#
# Links are transitive (A-B and B-C puts A, B and C in one campaign), computed with union-find.
# Incidents are never changed or merged; a campaign is an extra layer on top.
# Honest limits: a popular server (for example a web site many hosts browse) can link unrelated
# benign incidents; the slack value is a guess. Labels are never read here.

SEVERITY_ORDER = {"low": 0, "medium": 1, "high": 2}


def _windows(keyed: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """First and last alert time per (incident, by...) pair."""
    g = keyed[keyed["incident_key"] >= 0].dropna(subset=by)
    if g.empty:
        return pd.DataFrame(columns=["incident_key", *by, "first", "last"])
    out = g.groupby(["incident_key", *by], sort=False)["ts"].agg(["min", "max"]).reset_index()
    return out.rename(columns={"min": "first", "max": "last"})


def link_campaigns(keyed: pd.DataFrame, incidents: pd.DataFrame,
                   cfg: CorrelationConfig | None = None) -> tuple[pd.DataFrame, list[tuple]]:
    """Return (incidents + campaign_key column, list of links).

    campaign_key is 0, 1, 2, ... for incidents that belong to a campaign of 2 or more incidents,
    and -1 for incidents that stand alone. Each link is (incident_key_a, incident_key_b, reason).
    """
    cfg = cfg or CorrelationConfig()
    inc = incidents.copy()
    if inc.empty:
        inc["campaign_key"] = pd.Series(dtype=int)
        return inc, []
    pad = pd.Timedelta(seconds=cfg.campaign_gap_seconds)
    parent = {int(k): int(k) for k in inc["incident_key"]}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    links: list[tuple] = []

    def union(a: int, b: int, reason: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
            links.append((a, b, reason))

    src_of = dict(zip(inc["incident_key"].astype(int), inc["src_ip"], strict=True))

    if cfg.link_shared_target:
        w = _windows(keyed, ["dst_ip", "dst_port"])
        for _, grp in w.groupby(["dst_ip", "dst_port"], sort=False):
            if grp["incident_key"].nunique() < 2:
                continue
            rows = grp.sort_values("first").itertuples(index=False)
            anchor = next(rows)
            end = anchor.last
            for r in rows:   # sweep along time: overlapping windows chain together
                if r.first <= end + pad:
                    if src_of[int(r.incident_key)] != src_of[int(anchor.incident_key)]:
                        union(int(anchor.incident_key), int(r.incident_key), "shared-target")
                    if r.last > end:
                        end, anchor = r.last, r
                else:
                    anchor, end = r, r.last

    if cfg.link_reverse_direction:
        by_src = {ip: g for ip, g in inc.groupby("src_ip")}
        w = _windows(keyed, ["dst_ip"])
        for r in w.itertuples(index=False):
            others = by_src.get(r.dst_ip)
            if others is None:
                continue
            for o in others.itertuples(index=False):
                if int(o.incident_key) == int(r.incident_key):
                    continue
                if r.first <= o.last_seen + pad and o.first_seen <= r.last + pad:
                    union(int(r.incident_key), int(o.incident_key), "reverse-direction")

    roots = inc["incident_key"].astype(int).map(find)
    sizes = roots.value_counts()
    multi = sorted(r for r, n in sizes.items() if n >= 2)
    numbering = {r: i for i, r in enumerate(multi)}
    inc["campaign_key"] = roots.map(lambda r: numbering.get(r, -1)).astype(int)
    return inc, links


def summarize_campaigns(inc: pd.DataFrame, links: list[tuple]) -> pd.DataFrame:
    """One row per campaign (campaign_key >= 0)."""
    if inc.empty or "incident_key" not in inc:
        return pd.DataFrame()
    reasons: dict[int, set] = {}
    ck = dict(zip(inc["incident_key"].astype(int), inc["campaign_key"], strict=True))
    for a, _, why in links:
        reasons.setdefault(ck[a], set()).add(why)
    rows = []
    for key, g in inc[inc["campaign_key"] >= 0].groupby("campaign_key", sort=True):
        sources = sorted(g["src_ip"].unique())
        sev = max(g["severity"], key=lambda s: SEVERITY_ORDER.get(s, 0))
        first, last = g["first_seen"].min(), g["last_seen"].max()
        why = sorted(reasons.get(int(key), set()))
        more = f" and {len(sources) - 5} more" if len(sources) > 5 else ""
        shown = ", ".join(sources[:5]) + more
        rows.append({
            "campaign_key": int(key),
            "incident_keys": [int(k) for k in g["incident_key"]],
            "incident_count": int(len(g)),
            "source_count": len(sources),
            "sources": ", ".join(sources)[:1000],
            "alert_count": int(g["alert_count"].sum()),
            "first_seen": first,
            "last_seen": last,
            "max_score": float(g["max_score"].max()),
            "severity": sev,
            "link_reasons": ", ".join(why),
            "summary": (
                f"{len(g)} incidents from {len(sources)} source(s) ({shown}) between {first} and "
                f"{last}, {int(g['alert_count'].sum())} alerts, linked by: {', '.join(why)}; "
                f"highest member severity {sev}"
            ),
        })
    return pd.DataFrame(rows)


def evaluate_campaigns(keyed: pd.DataFrame, inc: pd.DataFrame, campaigns: pd.DataFrame) -> dict:
    """Benchmark-only measurement of campaigns (uses labels, never part of the live system)."""
    out: dict = {
        "campaigns": int(len(campaigns)),
        "incidents_in_campaigns": int((inc["campaign_key"] >= 0).sum()) if len(inc) else 0,
        "incidents_alone": int((inc["campaign_key"] < 0).sum()) if len(inc) else 0,
    }
    if campaigns.empty or "is_attack" not in keyed:
        return out
    ck = dict(zip(inc["incident_key"].astype(int), inc["campaign_key"], strict=True))
    rows = keyed[keyed["incident_key"] >= 0].assign(
        campaign_key=lambda d: d["incident_key"].astype(int).map(ck))
    rows = rows[rows["campaign_key"] >= 0]
    detail = []
    for key, g in rows.groupby("campaign_key", sort=True):
        c = campaigns.set_index("campaign_key").loc[key]
        labels = g["true_label"].value_counts().head(5) if "true_label" in g else pd.Series()
        detail.append({
            "campaign_key": int(key),
            "incidents": int(c["incident_count"]),
            "sources": int(c["source_count"]),
            "alerts": int(len(g)),
            "real_attack_share": round(float(g["is_attack"].astype(bool).mean()), 4),
            "link_reasons": c["link_reasons"],
            "top_true_labels": {str(k): int(v) for k, v in labels.items()},
        })
    out["detail"] = detail
    out["campaigns_all_false_alarms"] = sum(d["real_attack_share"] == 0 for d in detail)
    out["campaigns_at_least_90pct_real_attack"] = sum(d["real_attack_share"] >= 0.9 for d in detail)
    return out
