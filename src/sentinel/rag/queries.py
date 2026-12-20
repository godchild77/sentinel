"""Turn an incident or campaign into a plain-English search query.

The query describes BEHAVIOUR using only what the system can see: counts of hosts and ports, the
main target, the time span, and the pattern name from correlation. Ground-truth labels are never
used. A few rules of thumb add security vocabulary (for example "many connections to a login service
can be password guessing"). These rules are general knowledge, but they were written knowing which
attacks the benchmark contains, so incident-level retrieval scores are somewhat optimistic.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping

SERVICES = {
    21: "FTP file transfer", 22: "SSH remote login", 23: "Telnet remote login", 25: "SMTP mail",
    53: "DNS", 80: "HTTP web", 110: "POP3 mail", 139: "SMB file sharing", 143: "IMAP mail",
    443: "HTTPS web", 445: "SMB file sharing", 1433: "MS SQL database", 3306: "MySQL database",
    3389: "RDP remote desktop", 5900: "VNC remote desktop", 8080: "HTTP web (alternate port)",
    8443: "HTTPS web (alternate port)",
}
LOGIN_PORTS = {21, 22, 23, 110, 143, 445, 3389, 5900}
WEB_PORTS = {80, 443, 8080, 8443}


def _target(top_target: str | None) -> tuple[str | None, int | None]:
    if not top_target or ":" not in str(top_target):
        return None, None
    ip, _, port = str(top_target).rpartition(":")
    try:
        return ip, int(float(port))
    except ValueError:
        return ip, None


def _service(port: int | None) -> str:
    if port is None:
        return "an unknown service"
    return f"{SERVICES.get(port, 'an uncommon service')} on port {port}"


def _span(seconds: float | None) -> str:
    s = float(seconds or 0)
    if s <= 60:
        return "within about one minute"
    if s < 3600:
        return f"over about {round(s / 60)} minutes"
    return f"over about {s / 3600:.1f} hours"


def incident_query(inc: Mapping) -> str:
    """inc needs: pattern, alert_count, distinct_dst_ips, distinct_dst_ports, top_target,
    duration_s."""
    n = int(inc["alert_count"])
    ips, ports = int(inc["distinct_dst_ips"]), int(inc["distinct_dst_ports"])
    _, port = _target(inc.get("top_target"))
    when = _span(inc.get("duration_s"))
    pattern = inc.get("pattern", "mixed")
    if pattern == "port-scan-like":
        return (f"One source connected to {ports} different ports on {ips} host(s) {when}. "
                "Probing many ports of a host to find which network services are open: port "
                "scanning and service discovery.")
    if pattern == "host-sweep-like":
        return (f"One source contacted {ips} different hosts {when}. Sweeping a network range to "
                "find live hosts and the services they run.")
    base = f"One source made {n} suspicious connection(s) to {_service(port)} {when}"
    base += "." if ips == 1 else f", across {ips} hosts and {ports} ports."
    if pattern == "repeated-single-target":
        if port in LOGIN_PORTS:
            return base + (" Many repeated connections to a login service can be password "
                           "guessing or brute-force attempts to log in.")
        if port in WEB_PORTS:
            return base + (" A high volume of repeated requests to one web server can exhaust "
                           "its resources and deny service to legitimate users.")
        return base + " Repeated connections to one service can flood it or abuse it."
    if port in LOGIN_PORTS:
        return base + " Connections to a remote login service."
    return base


def campaign_query(camp: Mapping, members: Iterable[Mapping]) -> str:
    """camp needs: source_count, link_reasons, first_seen, last_seen. members: its incidents."""
    members = list(members)
    targets = Counter(m.get("top_target") for m in members if m.get("top_target"))
    ip, port = _target(targets.most_common(1)[0][0]) if targets else (None, None)
    reasons = str(camp.get("link_reasons", ""))
    span = _span((camp["last_seen"] - camp["first_seen"]).total_seconds()
                 if hasattr(camp["last_seen"], "__sub__") else 0)
    q = (f"{int(camp['source_count'])} hosts were involved in related suspicious connections "
         f"{span}.")
    if "shared-target" in reasons:
        q += f" Several hosts repeatedly contacted the same address on {_service(port)}."
    if "reverse-direction" in reasons:
        q += " That address also connected back to those hosts."
    if "shared-target" in reasons and "reverse-direction" in reasons:
        q += (" Repeated two-way contact between several hosts and one server can indicate "
              "remote control (command and control) traffic.")
    return q
