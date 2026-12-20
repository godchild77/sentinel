"""MITRE ATT&CK: download, parse and cut into chunks.

ATT&CK is a public catalogue of attacker techniques (for example T1046 Network Service Discovery),
published as one STIX JSON file. STIX is a graph: techniques are "attack-pattern" objects, and other
objects point at them with relationships such as "course-of-action mitigates attack-pattern" and
"x-mitre-detection-strategy detects attack-pattern".

We turn each live technique (not revoked, not deprecated) into one text document: name, ID, tactics,
description, detection analytics and mitigation names. Long documents are cut into chunks small
enough for the embedding model, and every chunk repeats the technique name so it makes sense alone.

Licensing: ATT&CK is (c) The MITRE Corporation. The copyright statement found in the file is kept
with the index and returned with every search result. The raw file and the built index stay out of
git (data/knowledge/ is ignored). Check MITRE's terms of use before redistributing anything.
"""
from __future__ import annotations

import json
import logging
import re
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

ATTACK_URL = ("https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/"
              "enterprise-attack/enterprise-attack.json")
DEFAULT_NOTICE = ("MITRE ATT&CK content (c) The MITRE Corporation. ATT&CK is a registered "
                  "trademark of The MITRE Corporation.")


@dataclass
class Technique:
    technique_id: str
    name: str
    tactics: list[str]
    description: str
    url: str
    is_subtechnique: bool
    platforms: list[str] = field(default_factory=list)
    detections: list[str] = field(default_factory=list)
    mitigations: list[str] = field(default_factory=list)


@dataclass
class Chunk:
    chunk_id: str
    technique_id: str
    name: str
    tactics: str
    url: str
    text: str


def fetch_attack(dest: Path, url: str = ATTACK_URL, timeout: int = 120) -> Path:
    """Download the Enterprise ATT&CK bundle (about 55 MB) to `dest`."""
    if not url.startswith("https://"):
        raise ValueError("Only https URLs are accepted")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    log.info("Downloading %s", url)
    with urllib.request.urlopen(url, timeout=timeout) as resp, tmp.open("wb") as out:  # noqa: S310
        while block := resp.read(1 << 20):
            out.write(block)
    json.loads(tmp.read_text(encoding="utf-8"))["objects"]   # fail now if it is not a bundle
    tmp.replace(dest)
    log.info("Saved %s (%.1f MB)", dest, dest.stat().st_size / 1e6)
    return dest


_CITATION = re.compile(r"\(Citation:[^)]*\)")
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_HTML = re.compile(r"<[^>]+>")
_SPACES = re.compile(r"[ \t]+")


def clean_text(text: str) -> str:
    """Remove citation markers, markdown links (keep the words) and HTML tags."""
    text = _CITATION.sub("", text or "")
    text = _MD_LINK.sub(r"\1", text)
    text = _HTML.sub("", text)
    text = _SPACES.sub(" ", text)
    return "\n".join(line.strip() for line in text.splitlines()).strip()


def _external_id(obj: dict) -> tuple[str | None, str]:
    for ref in obj.get("external_references", []):
        if ref.get("source_name") == "mitre-attack":
            return ref.get("external_id"), ref.get("url", "")
    return None, ""


def _live(obj: dict) -> bool:
    return not obj.get("revoked") and not obj.get("x_mitre_deprecated")


def parse_bundle(path: Path) -> tuple[list[Technique], dict]:
    """Return (techniques, info). info holds the ATT&CK version and the copyright notice."""
    bundle = json.loads(Path(path).read_text(encoding="utf-8"))
    objs = bundle["objects"]
    by_id = {o["id"]: o for o in objs}
    info = {"attack_version": None, "attack_modified": None, "notice": DEFAULT_NOTICE}
    for o in objs:
        if o["type"] == "x-mitre-collection":
            info["attack_version"] = o.get("x_mitre_version")
            info["attack_modified"] = o.get("modified")
        if o["type"] == "marking-definition" and o.get("definition", {}).get("statement"):
            info["notice"] = o["definition"]["statement"]

    mitigations: dict[str, list[str]] = {}
    detections: dict[str, list[str]] = {}
    for r in objs:
        if r["type"] != "relationship" or not _live(r):
            continue
        src, tgt = by_id.get(r["source_ref"]), r["target_ref"]
        if src is None or not _live(src):
            continue
        if r["relationship_type"] == "mitigates" and src["type"] == "course-of-action":
            mitigations.setdefault(tgt, []).append(src["name"])
        elif r["relationship_type"] == "detects" and src["type"] == "x-mitre-detection-strategy":
            for ref in src.get("x_mitre_analytic_refs", [])[:3]:
                analytic = by_id.get(ref)
                if analytic and analytic.get("description"):
                    detections.setdefault(tgt, []).append(clean_text(analytic["description"]))

    techniques = []
    for o in objs:
        if o["type"] != "attack-pattern" or not _live(o):
            continue
        tid, url = _external_id(o)
        if not tid:
            continue
        techniques.append(Technique(
            technique_id=tid,
            name=o.get("name", ""),
            tactics=[p["phase_name"] for p in o.get("kill_chain_phases", [])
                     if p.get("kill_chain_name") == "mitre-attack"],
            description=clean_text(o.get("description", "")),
            url=url,
            is_subtechnique=bool(o.get("x_mitre_is_subtechnique")),
            platforms=list(o.get("x_mitre_platforms", [])),
            detections=detections.get(o["id"], []),
            mitigations=sorted(set(mitigations.get(o["id"], []))),
        ))
    techniques.sort(key=lambda t: t.technique_id)
    info["techniques"] = len(techniques)
    return techniques, info


def _split(text: str, max_chars: int) -> list[str]:
    """Split on paragraph, then sentence, boundaries so no piece exceeds max_chars."""
    pieces: list[str] = []
    for para in [p.strip() for p in text.split("\n") if p.strip()]:
        if len(para) <= max_chars:
            pieces.append(para)
            continue
        current = ""
        for sentence in re.split(r"(?<=[.!?])\s+", para):
            if current and len(current) + len(sentence) + 1 > max_chars:
                pieces.append(current)
                current = ""
            current = f"{current} {sentence}".strip()
            while len(current) > max_chars:   # a single huge sentence: hard cut
                pieces.append(current[:max_chars])
                current = current[max_chars:]
        if current:
            pieces.append(current)
    merged: list[str] = []   # glue small neighbours back together
    for p in pieces:
        if merged and len(merged[-1]) + len(p) + 1 <= max_chars:
            merged[-1] = f"{merged[-1]}\n{p}"
        else:
            merged.append(p)
    return merged


def chunk_techniques(techniques: list[Technique], max_chars: int = 900) -> list[Chunk]:
    """One or more chunks per technique; every chunk starts with a short header."""
    chunks = []
    for t in techniques:
        header = f"{t.name} ({t.technique_id}). Tactics: {', '.join(t.tactics) or 'none'}."
        body = t.description
        if t.detections:
            body += "\nDetection: " + " ".join(t.detections)
        if t.mitigations:
            body += "\nMitigations: " + ", ".join(t.mitigations) + "."
        for i, piece in enumerate(_split(body, max_chars - len(header) - 1) or [""]):
            chunks.append(Chunk(
                chunk_id=f"{t.technique_id}#{i}", technique_id=t.technique_id, name=t.name,
                tactics=", ".join(t.tactics), url=t.url, text=f"{header}\n{piece}".strip(),
            ))
    return chunks


def techniques_to_records(techniques: list[Technique]) -> list[dict]:
    return [asdict(t) for t in techniques]
