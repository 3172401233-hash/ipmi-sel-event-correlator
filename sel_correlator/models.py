"""Data model for SEL records, evidence and episodes.

Only Python 3.8.2 compatible constructs are used.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

ASSERTED = "asserted"
DEASSERTED = "deasserted"

#: Episode lifecycle states.
OPEN = "open"
RECOVERING = "recovering"
RECOVERED = "recovered"


@dataclass(frozen=True)
class SELRecord:
    """One IPMI System Event Log entry as observed by a collector.

    ``uptime_seconds`` is the BMC uptime counter stamped on the record by
    the BMC itself; it is the only clock trusted for correlation because
    collector wall-clock time is not comparable across collector restarts.
    ``source`` identifies the collector / fetch batch that delivered the
    record so duplicates keep their provenance.
    """

    record_id: int
    bmc_id: str
    sensor_type: str
    sensor_name: str
    event_type: str
    direction: str  # ASSERTED or DEASSERTED
    uptime_seconds: int
    power_state: str = "on"
    source: str = "collector"


@dataclass(frozen=True)
class MaintenanceWindow:
    """Half-open uptime interval ``[start_uptime, end_uptime)`` per BMC."""

    bmc_id: str
    start_uptime: int
    end_uptime: int

    def contains(self, bmc_id: str, uptime_seconds: int) -> bool:
        return (
            self.bmc_id == bmc_id
            and self.start_uptime <= uptime_seconds < self.end_uptime
        )


@dataclass
class Evidence:
    """A single record folded into an episode, with full provenance."""

    record_id: int
    direction: str
    uptime_seconds: int
    power_state: str
    sources: List[str] = field(default_factory=list)
    epoch: int = 0
    suppressed_by_maintenance: bool = False

    def add_source(self, source: str) -> None:
        if source not in self.sources:
            self.sources.append(source)


@dataclass
class Episode:
    """A failure episode: one assertion burst plus its recovery evidence."""

    episode_id: str
    bmc_id: str
    sensor_type: str
    sensor_name: str
    event_type: str
    epoch: int
    state: str = OPEN
    opened_uptime: int = 0
    last_uptime: int = 0
    recovering_since: Optional[int] = None
    recovered_uptime: Optional[int] = None
    assertions: List[Evidence] = field(default_factory=list)
    recovery_evidence: List[Evidence] = field(default_factory=list)

    @property
    def key(self) -> Tuple[str, str, str, str]:
        return (self.bmc_id, self.sensor_type, self.sensor_name, self.event_type)

    @property
    def provenance(self) -> List[str]:
        """All collector sources that contributed to this episode."""
        seen = []  # type: List[str]
        for ev in self.assertions + self.recovery_evidence:
            for src in ev.sources:
                if src not in seen:
                    seen.append(src)
        return seen
