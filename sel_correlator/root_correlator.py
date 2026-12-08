"""Deterministic root-cause compression above raw SEL episodes.

``EpisodeCorrelator`` preserves the exact SEL identity and lifecycle of a
single sensor/event key in one BMC uptime epoch.  This module links those
raw fragments into auditable root causes using only trusted BMC data:

* a genuine uptime reset bridges the active fragments that existed at the
  reset boundary to the same canonical sensor key in the new epoch;
* distinct power symptoms emitted in one short BMC-uptime burst on one BMC
  are clustered as one power root;
* non-power events and separated incidents remain independent.

Union decisions retain explicit ``RootLink`` reasons and every member
episode keeps its original evidence/provenance.
"""

import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, NamedTuple, Optional, Tuple

from .correlator import EpisodeCorrelator, OPENED
from .models import RECOVERED, SELRecord


ROOT_LINK_RESET = "uptime_reset_continuation"
ROOT_LINK_POWER_BURST = "power_burst_cluster"


@dataclass(frozen=True)
class RootLink(object):
    """One auditable edge between two raw episode fragments."""

    left_episode_id: str
    right_episode_id: str
    reason: str
    bmc_id: str
    uptime_seconds: Optional[int] = None
    record_id: Optional[int] = None


@dataclass
class RootCause(object):
    """One compressed, auditable root cause and its episode members."""

    root_id: str
    bmc_id: str
    kind: str
    seq: int
    episode_ids: List[str] = field(default_factory=list)
    links: List[RootLink] = field(default_factory=list)
    canonical: bool = True
    merged_into: Optional[str] = None
    engine: Any = None

    @property
    def episodes(self):
        if self.engine is None:
            return []
        return [
            episode
            for episode_id in self.episode_ids
            if (episode := self.engine.correlator.get_episode(episode_id))
            is not None
        ]

    @property
    def record_ids(self):
        values = set()
        for episode in self.episodes:
            for evidence in episode.assertions + episode.recovery_evidence:
                values.add(evidence.record_id)
        return sorted(values)

    @property
    def sources(self):
        seen = []  # type: List[str]
        for episode in self.episodes:
            for evidence in episode.assertions + episode.recovery_evidence:
                for source in evidence.sources:
                    if source not in seen:
                        seen.append(source)
        return seen

    @property
    def state(self):
        states = [episode.state for episode in self.episodes]
        if "open" in states:
            return "open"
        if "recovering" in states:
            return "recovering"
        if states and all(state == RECOVERED for state in states):
            return RECOVERED
        return "open"

    @property
    def is_open(self):
        return self.state != RECOVERED

    @property
    def first_uptime(self):
        values = [episode.opened_uptime for episode in self.episodes]
        return min(values) if values else None

    @property
    def last_uptime(self):
        values = [episode.last_uptime for episode in self.episodes]
        return max(values) if values else None


@dataclass(frozen=True)
class AlertSnapshot(object):
    """One deduplicated alert per canonical root cause."""

    alert_id: str
    root_id: str
    bmc_id: str
    status: str
    kind: str
    episode_count: int
    record_count: int
    sources: Tuple[str, ...]
    first_uptime: Optional[int]
    last_uptime: Optional[int]


RootIngestResult = NamedTuple(
    "RootIngestResult",
    [("disposition", str), ("episode", Any), ("root", Optional[RootCause]),
     ("record", SELRecord)],
)


POWER_TOKENS = (
    "power supply",
    "power unit",
    "power module",
    "power domain",
    "chassis power",
    "main power",
    "system power",
    "power fault",
    "power failure",
    "power loss",
    "power outage",
    "power event",
    "ac power",
    "dc power",
    "ac input",
    "dc output",
    "psu",
    "pdu",
    "power",
    "voltage",
    "current",
    "12v",
    "5v",
    "3.3v",
)

_SUPPLY_ID_RE = re.compile(
    r"(?:psu|pdu|power\s+supply|power\s+unit|power\s+module|supply)"
    r"\s*[-_:]?\s*(\d{1,2})\b",
    re.IGNORECASE,
)


def is_power_episode(episode):
    """Return True for sensors/events that can represent key power faults."""
    text = " ".join((
        episode.sensor_type or "",
        episode.sensor_name or "",
        episode.event_type or "",
    )).lower()
    return any(token in text for token in POWER_TOKENS)


def power_scope(episode):
    """Normalize a power episode to a supply-specific or chassis scope."""
    text = " ".join((
        episode.sensor_name or "",
        episode.sensor_type or "",
        episode.event_type or "",
    ))
    match = _SUPPLY_ID_RE.search(text)
    if match is not None:
        return "supply-{}".format(int(match.group(1)))
    return "chassis"


class RootCorrelator(object):
    """Compress raw :class:`Episode` fragments into deterministic roots."""

    def __init__(self, recovery_hold_seconds=300, rollover_slack=600,
                 maintenance_windows=None, power_burst_window_seconds=120):
        self.correlator = EpisodeCorrelator(
            recovery_hold_seconds=recovery_hold_seconds,
            rollover_slack=rollover_slack,
            maintenance_windows=maintenance_windows,
        )
        self.power_burst_window_seconds = power_burst_window_seconds
        self._roots = {}  # type: Dict[str, RootCause]
        self._root_parent = {}  # type: Dict[str, str]
        self._episode_root = {}  # type: Dict[str, str]
        self._links = []  # type: List[RootLink]
        self._pending_resets = {}  # type: Dict[str, Dict[Tuple[str, ...], str]]
        self._power_anchors = {}  # type: Dict[str, Dict[int, Deque[tuple]]]
        self._root_seq = 0

    @property
    def root_causes(self):
        roots = [root for root in self._roots.values() if root.canonical]
        roots.sort(key=lambda root: root.seq)
        return roots

    @property
    def all_root_groups(self):
        return list(self._roots.values())

    @property
    def links(self):
        return list(self._links)

    @property
    def open_alerts(self):
        return [root for root in self.root_causes if root.is_open]

    @property
    def open_alert_count(self):
        return len(self.open_alerts)

    def alerts(self):
        return [
            AlertSnapshot(
                alert_id=root.root_id,
                root_id=root.root_id,
                bmc_id=root.bmc_id,
                status=root.state,
                kind=root.kind,
                episode_count=len(root.episode_ids),
                record_count=len(root.record_ids),
                sources=tuple(root.sources),
                first_uptime=root.first_uptime,
                last_uptime=root.last_uptime,
            )
            for root in self.root_causes
        ]

    def root_for_episode(self, episode_id):
        initial_root_id = self._episode_root.get(episode_id)
        if initial_root_id is None:
            return None
        canonical_id = self._find_root(initial_root_id)
        return self._roots.get(canonical_id)

    def root_for_record(self, bmc_id, record_id):
        episode_id = self.correlator.episode_id_for_record(bmc_id, record_id)
        if episode_id is None:
            return None
        return self.root_for_episode(episode_id)

    def flush(self, bmc_id, uptime_seconds):
        return self.correlator.flush(bmc_id, uptime_seconds)

    def ingest(self, record):
        old_epoch = self.correlator.clock_epoch(record.bmc_id)
        result = self.correlator.ingest(record)

        reset_info = self.correlator.last_reset
        if reset_info is not None and reset_info.get("bmc_id") == record.bmc_id:
            self._pending_resets[record.bmc_id] = {
                key: episode_id
                for key, episode_id in reset_info.get("active", [])
            }

        episode = result.episode
        root = None
        if episode is not None:
            if episode.episode_id not in self._episode_root:
                root = self._create_root(episode)
            root = self.root_for_episode(episode.episode_id)

            if reset_info is not None and reset_info.get("bmc_id") == record.bmc_id:
                pending = self._pending_resets.get(record.bmc_id, {})
                old_episode_id = pending.pop(episode.key, None)
                if old_episode_id is not None:
                    root = self._union_episodes(
                        old_episode_id,
                        episode.episode_id,
                        ROOT_LINK_RESET,
                        record=record,
                    ) or root

            if result.disposition == OPENED:
                self._cluster_power_burst(episode, record)
                root = self.root_for_episode(episode.episode_id)

        return RootIngestResult(
            disposition=result.disposition,
            episode=episode,
            root=root,
            record=record,
        )

    def _create_root(self, episode):
        self._root_seq += 1
        root_id = "ROOT-{:06d}".format(self._root_seq)
        kind = "power" if is_power_episode(episode) else "event"
        root = RootCause(
            root_id=root_id,
            bmc_id=episode.bmc_id,
            kind=kind,
            seq=self._root_seq,
            episode_ids=[episode.episode_id],
            canonical=True,
            engine=self,
        )
        self._roots[root_id] = root
        self._root_parent[root_id] = root_id
        self._episode_root[episode.episode_id] = root_id
        return root

    def _find_root(self, root_id):
        parent = self._root_parent.get(root_id, root_id)
        if parent != root_id:
            self._root_parent[root_id] = self._find_root(parent)
            return self._root_parent[root_id]
        return root_id

    def _union_episodes(self, left_episode_id, right_episode_id, reason,
                        record=None):
        left_initial = self._episode_root.get(left_episode_id)
        right_initial = self._episode_root.get(right_episode_id)
        if left_initial is None or right_initial is None:
            return None

        left_root_id = self._find_root(left_initial)
        right_root_id = self._find_root(right_initial)
        if left_root_id == right_root_id:
            return self._roots[left_root_id]

        left_root = self._roots[left_root_id]
        right_root = self._roots[right_root_id]
        if left_root.seq > right_root.seq:
            left_root, right_root = right_root, left_root
            left_root_id, right_root_id = right_root_id, left_root_id

        link = RootLink(
            left_episode_id=left_episode_id,
            right_episode_id=right_episode_id,
            reason=reason,
            bmc_id=left_root.bmc_id,
            uptime_seconds=getattr(record, "uptime_seconds", None),
            record_id=getattr(record, "record_id", None),
        )
        left_root.links.append(link)
        self._links.append(link)
        left_root.episode_ids.extend(right_root.episode_ids)
        if "power" in (left_root.kind, right_root.kind):
            left_root.kind = "power"
        right_root.canonical = False
        right_root.merged_into = left_root.root_id
        self._root_parent[right_root.root_id] = left_root.root_id
        return left_root

    def _cluster_power_burst(self, episode, record):
        if not is_power_episode(episode):
            return

        root = self.root_for_episode(episode.episode_id)
        if root is not None:
            root.kind = "power"

        epochs = self._power_anchors.setdefault(episode.bmc_id, {})
        anchors = epochs.setdefault(episode.epoch, deque())
        now = episode.opened_uptime
        window = self.power_burst_window_seconds
        while anchors and now - anchors[0][0] > window:
            anchors.popleft()

        current_scope = power_scope(episode)
        for opened_uptime, candidate_id, candidate_scope in list(anchors):
            candidate = self.correlator.get_episode(candidate_id)
            if candidate is None:
                continue
            if candidate.bmc_id != episode.bmc_id:
                continue
            if candidate.epoch != episode.epoch:
                continue
            if candidate.state == RECOVERED:
                continue
            if not self._scopes_compatible(current_scope, candidate_scope):
                continue
            self._union_episodes(
                candidate_id,
                episode.episode_id,
                ROOT_LINK_POWER_BURST,
                record=record,
            )

        anchors.append((now, episode.episode_id, current_scope))

    @staticmethod
    def _scopes_compatible(left_scope, right_scope):
        # Chassis-level evidence can anchor a domain-wide power incident.
        # The same physical supply can produce several event types.  Two
        # differently numbered supplies are not merged from time proximity
        # alone; the caller's short burst window limits the search, but a
        # chassis/reset causal anchor is still required for cross-supply
        # compression.
        return (
            left_scope == "chassis"
            or right_scope == "chassis"
            or left_scope == right_scope
        )
