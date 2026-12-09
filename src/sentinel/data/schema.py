"""Column naming, identity columns and the normalised event model.

The raw CIC-IDS2017 CSVs have messy headers (leading spaces, 'Flow Bytes/s',
a duplicated 'Fwd Header Length'). We canonicalise once, at the boundary, so every
other module can rely on clean snake_case names.
"""
from __future__ import annotations

import re
from datetime import datetime

from pydantic import BaseModel, Field

LABEL_COL = "label"
TIME_COL = "timestamp"
IS_ATTACK_COL = "is_attack"
SOURCE_FILE_COL = "source_file"

# Columns that identify a flow but must NOT be fed to a model: an IP address or
# timestamp lets a model memorise the lab setup instead of learning behaviour.
IDENTITY_COLS = ("flow_id", "source_ip", "source_port", "destination_ip", TIME_COL)
META_COLS = (LABEL_COL, IS_ATTACK_COL, SOURCE_FILE_COL)

# Legitimate but dataset-specific: all attacks in CIC-IDS2017 target a few victim
# ports, so a model can score well by memorising ports. Kept as a feature by default
# and ablated explicitly in Phase 2 (see ARCHITECTURE.md decision D-004).
SHORTCUT_RISK_COLS = ("destination_port",)


def canonical_name(col: str) -> str:
    """'Flow Bytes/s ' -> 'flow_bytes_s';  'Fwd Header Length.1' -> 'fwd_header_length_1'."""
    s = col.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_")


def clean_label(label: str) -> str:
    """Normalise label text.

    The original files contain a non-ASCII dash ('Web Attack \\x96 Brute Force') whose
    bytes decode differently on different machines. Replace any run of non-printable /
    non-ASCII characters with '-'.
    """
    s = re.sub(r"[^\x20-\x7E]+", "-", str(label)).strip()
    return re.sub(r"\s*-\s*", " - ", s)


class NormalizedEvent(BaseModel):
    """The common event shape every Sentinel component speaks (storage, API, agent)."""

    event_id: str
    timestamp: datetime | None = None
    source_ip: str | None = None
    destination_ip: str | None = None
    source_port: int | None = None
    destination_port: int | None = None
    protocol: int | None = None
    label: str | None = Field(None, description="Ground-truth label if known (benchmark data)")
    is_attack: bool | None = None
    features: dict[str, float] = Field(default_factory=dict)
