import unittest

from sel_correlator import (
    ASSERTED,
    DEASSERTED,
    EpisodeCorrelator,
    MaintenanceWindow,
    SELRecord,
)
from sel_correlator import correlator as c
from sel_correlator.correlator import UPTIME_MAX


def rec(record_id, bmc="bmc-1", uptime=100, direction=ASSERTED,
        sensor_type="Temperature", sensor_name="CPU0 Temp",
        event_type="Upper Critical going high", power="on",
        source="collector-1"):
    return SELRecord(
        record_id=record_id,
        bmc_id=bmc,
        sensor_type=sensor_type,
        sensor_name=sensor_name,
        event_type=event_type,
        direction=direction,
        uptime_seconds=uptime,
        power_state=power,
        source=source,
    )


class CollectorRestartTest(unittest.TestCase):
    """Records from an old BMC uptime epoch must not become new incidents."""

    def test_replayed_records_after_restart_are_duplicates(self):
        corr = EpisodeCorrelator()
        first = corr.ingest(rec(1, uptime=100))
        self.assertEqual(first.disposition, c.OPENED)

        # Collector restarts and re-fetches the whole SEL.
        replay = corr.ingest(rec(1, uptime=100, source="collector-2"))
        self.assertEqual(replay.disposition, c.DUPLICATE)
        self.assertEqual(len(corr.episodes), 1)

        episode = corr.episodes[0]
        self.assertEqual(episode.state, "open")
        self.assertEqual(episode.provenance, ["collector-1", "collector-2"])
        self.assertEqual(episode.assertions[0].sources,
                         ["collector-1", "collector-2"])

    def test_unseen_backfill_from_old_epoch_is_stale(self):
        corr = EpisodeCorrelator()
        corr.ingest(rec(5, uptime=5000))

        # A record logged earlier (lower SEL id, older uptime) that this
        # collector never saw must not open a fresh episode.
        result = corr.ingest(rec(3, uptime=200, sensor_name="PSU1",
                               sensor_type="Power Supply"))
        self.assertEqual(result.disposition, c.STALE)
        self.assertEqual(len(corr.episodes), 1)
        self.assertEqual(len(corr.stale_records), 1)
        self.assertEqual(corr.stale_records[0].sources, ["collector-1"])

    def test_genuine_uptime_reset_opens_new_epoch(self):
        corr = EpisodeCorrelator()
        corr.ingest(rec(1, uptime=4000))
        # New SEL entry (higher id) with uptime far below the last value
        # and nowhere near the 32-bit wrap: the BMC rebooted.
        result = corr.ingest(rec(2, uptime=30))
        self.assertEqual(result.disposition, c.OPENED)
        self.assertEqual(len(corr.episodes), 2)
        self.assertEqual(corr.episodes[0].epoch, 0)
        self.assertEqual(corr.episodes[1].epoch, 1)
        self.assertNotEqual(corr.episodes[0].episode_id,
                            corr.episodes[1].episode_id)


class CounterWraparoundTest(unittest.TestCase):
    """32-bit uptime rollover keeps the epoch; provenance is preserved."""

    def test_rollover_does_not_split_episode(self):
        corr = EpisodeCorrelator()
        corr.ingest(rec(1, uptime=UPTIME_MAX - 10))
        # Counter wrapped past 2**32 and continued from zero.
        result = corr.ingest(rec(2, uptime=20))
        self.assertEqual(result.disposition, c.UPDATED)
        self.assertEqual(len(corr.episodes), 1)

        episode = corr.episodes[0]
        self.assertEqual(episode.epoch, 0)
        self.assertEqual(len(episode.assertions), 2)
        self.assertEqual([e.record_id for e in episode.assertions], [1, 2])

    def test_recovery_after_rollover(self):
        corr = EpisodeCorrelator(recovery_hold_seconds=60)
        corr.ingest(rec(1, uptime=UPTIME_MAX - 5))
        result = corr.ingest(rec(2, uptime=30, direction=DEASSERTED))
        self.assertEqual(result.disposition, c.RECOVERING_NOW)
        # 35 effective seconds since recovery started; not yet recovered.
        corr.flush("bmc-1", 30 + 59)
        self.assertEqual(corr.episodes[0].state, "recovering")
        corr.flush("bmc-1", 30 + 60)
        self.assertEqual(corr.episodes[0].state, "recovered")


class CrossBmcTest(unittest.TestCase):
    """Identical events on different BMCs are independent episodes."""

    def test_same_sensor_on_two_bmcs(self):
        corr = EpisodeCorrelator()
        corr.ingest(rec(1, bmc="bmc-a", uptime=100))
        corr.ingest(rec(1, bmc="bmc-b", uptime=100))
        self.assertEqual(len(corr.episodes), 2)
        self.assertEqual({e.bmc_id for e in corr.episodes},
                         {"bmc-a", "bmc-b"})

    def test_recovery_on_one_bmc_does_not_close_the_other(self):
        corr = EpisodeCorrelator(recovery_hold_seconds=10)
        corr.ingest(rec(1, bmc="bmc-a", uptime=100))
        corr.ingest(rec(1, bmc="bmc-b", uptime=100))
        corr.ingest(rec(2, bmc="bmc-a", uptime=120, direction=DEASSERTED))
        corr.flush("bmc-a", 130)

        by_bmc = {e.bmc_id: e for e in corr.episodes}
        self.assertEqual(by_bmc["bmc-a"].state, "recovered")
        self.assertEqual(by_bmc["bmc-b"].state, "open")


class RecoveryDelayTest(unittest.TestCase):
    """Recovery requires a hold interval of clean uptime with power on."""

    def test_recovery_hold_and_flap(self):
        corr = EpisodeCorrelator(recovery_hold_seconds=60)
        corr.ingest(rec(1, uptime=100))

        result = corr.ingest(rec(2, uptime=120, direction=DEASSERTED))
        self.assertEqual(result.disposition, c.RECOVERING_NOW)

        # Re-assertion inside the hold window: same episode flaps open.
        result = corr.ingest(rec(3, uptime=150))
        self.assertEqual(result.disposition, c.REOPENED)
        self.assertEqual(len(corr.episodes), 1)

        corr.ingest(rec(4, uptime=160, direction=DEASSERTED))
        corr.flush("bmc-1", 219)
        self.assertEqual(corr.episodes[0].state, "recovering")
        corr.flush("bmc-1", 220)
        episode = corr.episodes[0]
        self.assertEqual(episode.state, "recovered")
        self.assertEqual(len(episode.recovery_evidence), 2)
        self.assertEqual([e.record_id for e in episode.recovery_evidence],
                         [2, 4])

    def test_power_off_deassert_is_not_recovery(self):
        corr = EpisodeCorrelator(recovery_hold_seconds=10)
        corr.ingest(rec(1, uptime=100))
        result = corr.ingest(rec(2, uptime=120, direction=DEASSERTED,
                               power="off"))
        self.assertEqual(result.disposition, c.UPDATED)
        self.assertEqual(corr.episodes[0].state, "open")
        # Evidence is still attached to the episode with its provenance.
        self.assertEqual(len(corr.episodes[0].recovery_evidence), 1)

    def test_new_assertion_after_recovery_is_new_episode(self):
        corr = EpisodeCorrelator(recovery_hold_seconds=10)
        corr.ingest(rec(1, uptime=100))
        corr.ingest(rec(2, uptime=110, direction=DEASSERTED))
        corr.flush("bmc-1", 120)
        self.assertEqual(corr.episodes[0].state, "recovered")

        result = corr.ingest(rec(3, uptime=200))
        self.assertEqual(result.disposition, c.OPENED)
        self.assertEqual(len(corr.episodes), 2)


class MaintenanceWindowTest(unittest.TestCase):

    def test_events_in_window_are_suppressed_with_provenance(self):
        corr = EpisodeCorrelator(
            maintenance_windows=[MaintenanceWindow("bmc-1", 50, 150)])
        result = corr.ingest(rec(1, uptime=100, source="collector-9"))
        self.assertEqual(result.disposition, c.MAINTENANCE)
        self.assertEqual(corr.episodes, [])
        self.assertEqual(len(corr.suppressed_records), 1)
        self.assertTrue(corr.suppressed_records[0].suppressed_by_maintenance)
        self.assertEqual(corr.suppressed_records[0].sources, ["collector-9"])

    def test_event_outside_window_opens_episode(self):
        corr = EpisodeCorrelator(
            maintenance_windows=[MaintenanceWindow("bmc-1", 50, 150)])
        result = corr.ingest(rec(1, uptime=200))
        self.assertEqual(result.disposition, c.OPENED)


class MiscTest(unittest.TestCase):

    def test_orphan_deassert_is_ignored(self):
        corr = EpisodeCorrelator()
        result = corr.ingest(rec(1, direction=DEASSERTED))
        self.assertEqual(result.disposition, c.ORPHAN)
        self.assertEqual(corr.episodes, [])

    def test_distinct_event_types_do_not_merge(self):
        corr = EpisodeCorrelator()
        corr.ingest(rec(1, uptime=100, event_type="Upper Critical going high"))
        corr.ingest(rec(2, uptime=101, event_type="Upper Non-critical going high"))
        self.assertEqual(len(corr.episodes), 2)


if __name__ == "__main__":
    unittest.main()
