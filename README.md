# ipmi-sel-event-correlator

Correlate IPMI System Event Log records into auditable failure episodes and
compress related episode fragments into stable root causes.

Requires Python 3.8.2+ and the standard library only.

## Quick checks

```bash
python -m unittest
python bench/replay_acceptance.py --records 100000
```

The replay writes `artifacts/sel-replay-report.json` unless
`--no-write-report` is passed.

## Why not a time-window deduper

A collector restart can re-fetch the whole SEL, so the same records arrive
again with fresh collector wall-clock timestamps. Grouping only by arrival
time or by a short wall-clock window therefore misses replays whose arrivals
are far apart and can merge independent incidents that happen to be close
in collection time.

This implementation uses BMC-stamped uptime, SEL record identity and
sensor/event identity. Collector source strings are retained as provenance,
but never used as the correlation clock.

## Two-layer model

### Raw episodes: `EpisodeCorrelator`

An `Episode` is one sensor/event key in one BMC uptime epoch:

```text
(bmc_id, sensor_type, sensor_name, event_type, uptime_epoch)
```

Rules:

1. **Exact duplicates merge by identity.** `(bmc_id, record_id)` already seen
   is a collector replay. The existing evidence receives the new source and
   the same episode/root is returned; no new alert is created.
2. **SEL high-water mark quarantines backfill.** A new record with an id
   older than the newest id seen for that BMC is kept in
   `stale_records` with provenance and never opens or mutates an episode.
3. **Uptime wrap stays in the same epoch.** A backward uptime delta equal
   to a 32-bit counter wrap within `rollover_slack` advances the wrap count
   and keeps the episode continuous.
4. **A large backward uptime jump starts a new epoch.** Open episodes from
   the old epoch stop accepting records. The reset boundary and its active
   episode IDs are exposed as `correlator.last_reset` for the root layer.
5. **Assertions fold into the open episode.** Re-assertion during recovery
   hold reopens the same episode instead of creating a duplicate.
6. **Recovery is delayed.** A power-on deassert moves an episode to
   `recovering`; it becomes `recovered` after `recovery_hold_seconds` of
   effective uptime, via a later record or `flush(bmc_id, uptime)`.
7. **Power-off deasserts are not recovery.** A deassert while
   `power_state != "on"` is attached as evidence but leaves the episode
   open because sensors can clear during power loss.
8. **Maintenance suppresses without deleting.** Records inside a configured
   per-BMC half-open uptime window are stored in `suppressed_records` and
   produce no episode.
9. **Provenance is retained.** Every evidence item keeps its collector
   sources; every root keeps explicit merge links and member episode IDs.

The hot path uses record/episode indexes and per-BMC recovery heaps.
Duplicate lookup and recovery expiration are not linear scans over all
episodes.

### Root causes: `RootCorrelator`

Raw episodes are conservative fragments. `RootCorrelator` unions them into
`RootCause` groups and emits one `AlertSnapshot` per canonical root:

- **Reset continuation:** when a genuine BMC reset occurs, the active keys
  at the boundary are recorded. If the same stable sensor/event key appears
  in the new epoch, the old and new episodes are linked with
  `uptime_reset_continuation`.
- **Power burst clustering:** distinct power sensors/events on one BMC whose
  opening uptimes fall within `power_burst_window_seconds` are linked with
  `power_burst_cluster`. Chassis-level evidence can anchor supply-specific
  symptoms; separated bursts and recovered-then-recurred incidents remain
  separate.
- **Cross-BMC isolation:** all grouping is scoped by `bmc_id`.
- **No speculative merge for non-power events:** ordinary sensor episodes
  remain singleton roots unless an explicit reset identity bridge applies.

Every union creates a `RootLink` with the two episode IDs, reason, BMC,
uptime and triggering record id. Merged root objects remain in
`all_root_groups` with `canonical=False` and `merged_into`; `root_causes`
returns the canonical audit groups in deterministic creation order.

## API sketch

```python
from sel_correlator import (
    EpisodeCorrelator, RootCorrelator, SELRecord, MaintenanceWindow,
    ASSERTED, DEASSERTED,
)

correlator = RootCorrelator(
    recovery_hold_seconds=300,
    rollover_slack=600,
    power_burst_window_seconds=120,
    maintenance_windows=[MaintenanceWindow("bmc-1", 1000, 2000)],
)
result = correlator.ingest(record)
root = result.root

correlator.flush("bmc-1", current_bmc_uptime_seconds)

for root in correlator.root_causes:
    print(root.root_id, root.state, root.record_ids, root.sources)
print(correlator.alerts())
```

The lower-level `EpisodeCorrelator` remains available for callers that only
need raw episode lifecycle dispositions.

## Layout

- `sel_correlator/models.py` — `SELRecord`, `Evidence`, `Episode`,
  `MaintenanceWindow` and lifecycle constants.
- `sel_correlator/correlator.py` — raw episode state machine, BMC clock,
  duplicate/stale handling, recovery heap and indexes.
- `sel_correlator/root_correlator.py` — deterministic root union, reset
  bridges, power-burst clustering, audit links and alert snapshots.
- `sel_correlator/acceptance.py` — curated narratives, seeded high-volume
  generator, ground-truth metrics, latency and RSS measurement.
- `bench/replay_acceptance.py` — command-line replay entry point.
- `tests/test_correlator.py` — original contract suite for the public
  `EpisodeCorrelator` behavior and platform smoke command.
- `tests/test_root_correlation.py` — root compression, reset/wrap,
  isolation, suppression and recurrence tests.
- `tests/test_acceptance_replay.py` — curated gates and seeded stream
  metrics, including the full 100k gate.

## Latest deterministic replay

Seed `20261209`; the full command is
`python bench/replay_acceptance.py --records 100000`.

Curated narratives:

| Case | Actions | Raw episodes | Roots |
| --- | ---: | ---: | ---: |
| `A_power_burst_duplicates_recovery` | 10 | 3 | 1 |
| `B_power_fault_spans_bmc_reset` | 13 | 4 | 1 |
| `C_uptime_wraparound_recovery` | 7 | 2 | 1 |
| `D_multi_node_independent` | 34 | 14 | 8 |
| `E_maintenance_window` | 3 | 2 | 2 |
| `F_recovered_then_recur` | 4 | 2 | 2 |

High-volume stream:

- Unique records: `100001`; ingest calls including replays: `198343`.
- Raw episodes: `34478`; canonical roots: `30228`; key power roots:
  `21772`.
- Ground-truth misses: `0`; split roots: `0` (`0.00%`); false merges: `0`.
- Ingest latency: p50 `4.248 µs`, p95 `23.264 µs`, p99 `38.388 µs`.
- Peak RSS: about `200 MB`, below the `512 MB` gate.
- All gates in `artifacts/sel-replay-report.json` pass, including p99 below
  `10 ms`, split rate below `1%`, zero key-power misses and bounded memory.

The metrics compare predicted canonical roots against generated ground
truth by record identity. A split counts a ground-truth root represented
by multiple predicted roots; a false merge counts one predicted root
containing records from multiple ground-truth roots.
