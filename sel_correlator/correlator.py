"""Episode correlation engine.

The correlator trusts the BMC uptime counter (not collector wall-clock
time) to order and group SEL records.  It keeps the public API used by the
original contract tests while adding O(1) record/episode indexes and a
per-BMC recovery deadline heap so long replay streams stay linear.
"""

import heapq
from collections import namedtuple
from typing import Dict, List, Optional, Tuple

from .models import (
    ASSERTED,
    DEASSERTED,
    OPEN,
    RECOVERED,
    RECOVERING,
    Evidence,
    Episode,
    MaintenanceWindow,
    SELRecord,
)

#: Dispositions returned by :meth:`EpisodeCorrelator.ingest`.
OPENED = "opened"
UPDATED = "updated"
REOPENED = "reopened"
RECOVERING_NOW = "recovering"
RECOVERED_NOW = "recovered"
DUPLICATE = "duplicate"
STALE = "stale"
MAINTENANCE = "maintenance"
ORPHAN = "orphan"

IngestResult = namedtuple("IngestResult", ["disposition", "episode"])

#: 32-bit BMC uptime counter, seconds.
UPTIME_MAX = 0xFFFFFFFF


class _BmcClock(object):
    """Per-BMC uptime clock with reset and wraparound detection."""

    def __init__(self, rollover_slack):
        self.last_uptime = None  # type: Optional[int]
        self.rollovers = 0
        self.epoch = 0
        self.epoch_floor = 0  # effective uptime at which the epoch began
        self.max_record_id = -1
        self.rollover_slack = rollover_slack

    def effective(self, uptime_seconds):
        return self.rollovers * (UPTIME_MAX + 1) + uptime_seconds

    def observe(self, record):
        """Advance the clock for a genuinely new record.

        Returns ``(effective_uptime, is_stale)``.  Records whose SEL record
        id is not newer than anything seen before are backfill from an old
        uptime epoch and must not move the clock or become new incidents.
        """
        if record.record_id <= self.max_record_id:
            return self.effective(record.uptime_seconds), True

        self.max_record_id = record.record_id
        uptime = record.uptime_seconds

        if self.last_uptime is not None and uptime < self.last_uptime:
            wrapped = (UPTIME_MAX - self.last_uptime) + uptime + 1
            if wrapped <= self.rollover_slack:
                # Counter rolled over 2**32; same uptime epoch.
                self.rollovers += 1
            else:
                # Genuine BMC reboot: uptime went backwards by far more
                # than a wraparound, so a new uptime epoch begins.
                self.epoch += 1
                self.rollovers = 0
                self.epoch_floor = uptime

        self.last_uptime = uptime
        return self.effective(uptime), False


class EpisodeCorrelator(object):
    """Fold SEL records into auditable episodes with recovery evidence."""

    def __init__(self, recovery_hold_seconds=300, rollover_slack=600,
                 maintenance_windows=None):
        self.recovery_hold_seconds = recovery_hold_seconds
        self.rollover_slack = rollover_slack
        self.maintenance_windows = list(maintenance_windows or [])
        self._clocks = {}  # type: Dict[str, _BmcClock]
        self._episodes = []  # type: List[Episode]
        self._episode_by_id = {}  # type: Dict[str, Episode]
        self._open = {}  # type: Dict[Tuple[str, str, str, str], Episode]
        self._seen = {}  # type: Dict[Tuple[str, int], Evidence]
        self._record_owner = {}  # type: Dict[Tuple[str, int], str]
        self._stale = []  # type: List[Evidence]
        self._suppressed = []  # type: List[Evidence]
        self._recovery_heaps = {}  # type: Dict[str, list]
        self._seq = 0
        self.last_reset = None

    @property
    def episodes(self):
        return list(self._episodes)

    @property
    def stale_records(self):
        """Backfilled records from old uptime epochs (provenance kept)."""
        return list(self._stale)

    @property
    def suppressed_records(self):
        """Records suppressed by maintenance windows (provenance kept)."""
        return list(self._suppressed)

    def add_maintenance_window(self, window):
        # type: (MaintenanceWindow) -> None
        self.maintenance_windows.append(window)

    def _clock(self, bmc_id):
        clock = self._clocks.get(bmc_id)
        if clock is None:
            clock = self._clocks[bmc_id] = _BmcClock(self.rollover_slack)
        return clock

    def clock_epoch(self, bmc_id):
        return self._clock(bmc_id).epoch

    def active_episodes(self, bmc_id=None):
        if bmc_id is None:
            return list(self._open.values())
        return [episode for episode in self._open.values()
                if episode.bmc_id == bmc_id]

    def get_episode(self, episode_id):
        return self._episode_by_id.get(episode_id)

    def episode_id_for_record(self, bmc_id, record_id):
        return self._record_owner.get((bmc_id, record_id))

    def _in_maintenance(self, record):
        return any(
            window.contains(record.bmc_id, record.uptime_seconds)
            for window in self.maintenance_windows
        )

    def _schedule_recovery(self, episode, recovering_since):
        deadline = recovering_since + self.recovery_hold_seconds
        heap = self._recovery_heaps.setdefault(episode.bmc_id, [])
        heapq.heappush(
            heap,
            (deadline, episode.epoch, episode.key,
             episode.episode_id, recovering_since),
        )

    def _finalize_recoveries(self, bmc_id, effective_now):
        clock = self._clocks.get(bmc_id)
        heap = self._recovery_heaps.get(bmc_id)
        if clock is None or not heap:
            return []

        finalized = []
        current_epoch = clock.epoch
        while heap and heap[0][0] <= effective_now:
            _deadline, epoch, _key, episode_id, since = heapq.heappop(heap)
            episode = self._episode_by_id.get(episode_id)
            if episode is None:
                continue
            if episode.epoch != epoch or episode.epoch != current_epoch:
                continue
            if episode.state != RECOVERING:
                continue
            if episode.recovering_since != since:
                continue
            episode.state = RECOVERED
            episode.recovered_uptime = effective_now
            self._open.pop(episode.key, None)
            finalized.append(episode)
        return finalized

    def flush(self, bmc_id, uptime_seconds):
        """Close recovering episodes as of the given current BMC uptime."""
        clock = self._clock(bmc_id)
        return self._finalize_recoveries(
            bmc_id, clock.effective(uptime_seconds)
        )

    def ingest(self, record):
        # type: (SELRecord) -> IngestResult
        self.last_reset = None
        clock = self._clock(record.bmc_id)
        seen_key = (record.bmc_id, record.record_id)

        # 1. Exact duplicate (same SEL entry re-delivered, e.g. after a
        #    collector restart): merge provenance, change nothing else.
        prior = self._seen.get(seen_key)
        if prior is not None:
            prior.add_source(record.source)
            owner_id = self._record_owner.get(seen_key)
            episode = self._episode_by_id.get(owner_id) if owner_id else None
            return IngestResult(DUPLICATE, episode)

        evidence = Evidence(
            record_id=record.record_id,
            direction=record.direction,
            uptime_seconds=record.uptime_seconds,
            power_state=record.power_state,
            sources=[record.source],
        )
        self._seen[seen_key] = evidence

        # 2. Stale backfill from an old uptime epoch: keep provenance but
        #    never open or mutate episodes with it.
        epoch_before = clock.epoch
        effective, stale = clock.observe(record)
        evidence.epoch = clock.epoch
        if stale:
            self._stale.append(evidence)
            return IngestResult(STALE, None)

        if clock.epoch != epoch_before:
            active_snapshot = [
                (key, episode.episode_id)
                for key, episode in list(self._open.items())
                if episode.bmc_id == record.bmc_id
            ]
            self.last_reset = {
                "bmc_id": record.bmc_id,
                "old_epoch": epoch_before,
                "new_epoch": clock.epoch,
                "record_id": record.record_id,
                "effective_uptime": effective,
                "active": active_snapshot,
            }
            # Uptime reset: episodes from the previous epoch can never
            # receive their recovery evidence in this epoch, so stop
            # folding new events into them.  A root layer may bridge the
            # old and new fragments when identity/state proves continuity.
            for key, episode in list(self._open.items()):
                if episode.bmc_id == record.bmc_id:
                    del self._open[key]

        # 3. Maintenance window: suppress, but keep the evidence.
        if self._in_maintenance(record):
            evidence.suppressed_by_maintenance = True
            self._suppressed.append(evidence)
            return IngestResult(MAINTENANCE, None)

        # 4. Finalize pending recoveries before folding the new record in.
        self._finalize_recoveries(record.bmc_id, effective)

        key = (
            record.bmc_id,
            record.sensor_type,
            record.sensor_name,
            record.event_type,
        )
        episode = self._open.get(key)

        if record.direction == ASSERTED:
            if episode is None:
                episode = self._new_episode(record, clock.epoch, effective)
                episode.assertions.append(evidence)
                self._record_owner[seen_key] = episode.episode_id
                self._open[key] = episode
                return IngestResult(OPENED, episode)
            episode.assertions.append(evidence)
            self._record_owner[seen_key] = episode.episode_id
            episode.last_uptime = effective
            if episode.state == RECOVERING:
                # Flap inside the hold window: still the same episode.
                episode.state = OPEN
                episode.recovering_since = None
                return IngestResult(REOPENED, episode)
            return IngestResult(UPDATED, episode)

        # DEASSERTED
        if episode is None:
            return IngestResult(ORPHAN, None)
        episode.recovery_evidence.append(evidence)
        self._record_owner[seen_key] = episode.episode_id
        episode.last_uptime = effective
        if record.power_state != "on":
            # Sensors clear when power drops; that is not recovery.
            return IngestResult(UPDATED, episode)
        if episode.state == OPEN:
            episode.state = RECOVERING
            episode.recovering_since = effective
            self._schedule_recovery(episode, effective)
            disposition = RECOVERING_NOW
        else:
            disposition = UPDATED
        self._finalize_recoveries(record.bmc_id, effective)
        if episode.state == RECOVERED:
            return IngestResult(RECOVERED_NOW, episode)
        return IngestResult(disposition, episode)

    def _new_episode(self, record, epoch, effective):
        self._seq += 1
        episode = Episode(
            episode_id="{}:e{}:{}".format(record.bmc_id, epoch, self._seq),
            bmc_id=record.bmc_id,
            sensor_type=record.sensor_type,
            sensor_name=record.sensor_name,
            event_type=record.event_type,
            epoch=epoch,
            opened_uptime=effective,
            last_uptime=effective,
        )
        self._episodes.append(episode)
        self._episode_by_id[episode.episode_id] = episode
        return episode
