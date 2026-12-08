import unittest
from dataclasses import replace

from sel_correlator import (
    ASSERTED,
    DEASSERTED,
    MaintenanceWindow,
    RootCorrelator,
    SELRecord,
)
from sel_correlator.root_correlator import (
    ROOT_LINK_POWER_BURST,
    ROOT_LINK_RESET,
)
from sel_correlator.correlator import UPTIME_MAX


def make_record(record_id, bmc_id="bmc-1", uptime_seconds=100,
                direction=ASSERTED, sensor_type="Power Supply",
                sensor_name="PSU1", event_type="Power Supply Failure",
                power_state="on", source="collector-1"):
    return SELRecord(
        record_id=record_id,
        bmc_id=bmc_id,
        sensor_type=sensor_type,
        sensor_name=sensor_name,
        event_type=event_type,
        direction=direction,
        uptime_seconds=uptime_seconds,
        power_state=power_state,
        source=source,
    )


class PowerBurstRootTest(unittest.TestCase):
    def test_distinct_power_symptoms_compress_to_one_auditable_root(self):
        correlator = RootCorrelator()
        psu = make_record(1, uptime_seconds=100, sensor_name="PSU1")
        chassis = make_record(
            2, uptime_seconds=101, sensor_type="Power Unit",
            sensor_name="Chassis Power", event_type="Power Lost",
        )
        voltage = make_record(
            3, uptime_seconds=102, sensor_type="Voltage",
            sensor_name="12V Rail", event_type="Undervoltage",
        )
        for record in (psu, chassis, voltage):
            correlator.ingest(record)

        self.assertEqual(len(correlator.correlator.episodes), 3)
        self.assertEqual(len(correlator.root_causes), 1)
        root = correlator.root_causes[0]
        self.assertEqual(root.kind, "power")
        self.assertEqual(len(root.episode_ids), 3)
        reasons = {link.reason for link in root.links}
        self.assertEqual(reasons, {ROOT_LINK_POWER_BURST})
        self.assertEqual(root.record_ids, [1, 2, 3])

    def test_replayed_records_merge_provenance_into_same_root(self):
        correlator = RootCorrelator()
        first = make_record(1, uptime_seconds=100)
        replay = replace(first, source="collector-2")
        correlator.ingest(first)
        result = correlator.ingest(replay)

        self.assertEqual(result.disposition, "duplicate")
        self.assertEqual(len(correlator.root_causes), 1)
        root = correlator.root_causes[0]
        self.assertEqual(root.sources, ["collector-1", "collector-2"])
        self.assertEqual(len(root.episode_ids), 1)
        self.assertEqual(correlator.open_alert_count, 1)
        alerts = correlator.alerts()
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].alert_id, root.root_id)


class ResetAndWrapRootTest(unittest.TestCase):
    def test_reset_bridges_same_power_root_across_epochs(self):
        correlator = RootCorrelator()
        old = make_record(1, uptime_seconds=4000)
        correlator.ingest(old)
        reset_fragment = make_record(2, uptime_seconds=30)
        result = correlator.ingest(reset_fragment)

        self.assertEqual(result.disposition, "opened")
        self.assertEqual(len(correlator.correlator.episodes), 2)
        self.assertEqual(len(correlator.root_causes), 1)
        root = correlator.root_causes[0]
        reset_links = [
            link for link in root.links if link.reason == ROOT_LINK_RESET
        ]
        self.assertEqual(len(reset_links), 1)
        self.assertEqual(reset_links[0].record_id, 2)
        self.assertEqual(root.state, "open")

    def test_wraparound_remains_one_raw_episode_and_root(self):
        correlator = RootCorrelator()
        correlator.ingest(make_record(1, uptime_seconds=UPTIME_MAX - 10))
        result = correlator.ingest(make_record(
            2, uptime_seconds=20, sensor_type="Voltage",
            sensor_name="12V Rail", event_type="Undervoltage",
        ))
        self.assertEqual(result.disposition, "opened")
        self.assertEqual(len(correlator.correlator.episodes), 2)
        self.assertEqual(len(correlator.root_causes), 1)
        self.assertTrue(any(
            link.reason == ROOT_LINK_POWER_BURST
            for link in correlator.root_causes[0].links
        ))

    def test_independent_recurrence_after_recovery_is_separate_root(self):
        correlator = RootCorrelator(recovery_hold_seconds=10)
        correlator.ingest(make_record(1, uptime_seconds=100))
        correlator.ingest(make_record(
            2, uptime_seconds=110, direction=DEASSERTED,
        ))
        correlator.flush("bmc-1", 120)
        correlator.ingest(make_record(3, uptime_seconds=200))

        self.assertEqual(len(correlator.correlator.episodes), 2)
        self.assertEqual(len(correlator.root_causes), 2)
        self.assertEqual(correlator.root_causes[0].state, "recovered")
        self.assertEqual(correlator.root_causes[1].state, "open")
        self.assertEqual(correlator.open_alert_count, 1)


class IsolationAndSuppressionTest(unittest.TestCase):
    def test_same_events_on_different_bmcs_are_independent_roots(self):
        correlator = RootCorrelator()
        correlator.ingest(make_record(1, bmc_id="bmc-a", uptime_seconds=100))
        correlator.ingest(make_record(1, bmc_id="bmc-b", uptime_seconds=100))
        roots = correlator.root_causes
        self.assertEqual(len(roots), 2)
        self.assertEqual({root.bmc_id for root in roots}, {"bmc-a", "bmc-b"})

    def test_separated_power_bursts_do_not_merge(self):
        correlator = RootCorrelator(power_burst_window_seconds=60)
        correlator.ingest(make_record(
            1, uptime_seconds=100, sensor_name="PSU-A",
        ))
        correlator.ingest(make_record(
            2, uptime_seconds=101, sensor_type="Power Unit",
            sensor_name="Chassis-A", event_type="Power Lost",
        ))
        # Much later, after the first burst window and recovery hold.
        correlator.ingest(make_record(
            3, uptime_seconds=10000, sensor_name="PSU-B",
        ))
        self.assertEqual(len(correlator.root_causes), 2)
        self.assertEqual(len(correlator.root_causes[0].episode_ids), 2)
        self.assertEqual(len(correlator.root_causes[1].episode_ids), 1)

    def test_distinct_supply_ids_without_chassis_anchor_remain_separate(self):
        correlator = RootCorrelator(power_burst_window_seconds=120)
        correlator.ingest(make_record(
            1, uptime_seconds=100, sensor_name="PSU1",
        ))
        correlator.ingest(make_record(
            2, uptime_seconds=101, sensor_name="PSU2",
        ))
        self.assertEqual(len(correlator.root_causes), 2)
        self.assertEqual(
            {root.kind for root in correlator.root_causes}, {"power"},
        )

    def test_maintenance_records_are_suppressed_not_rooted(self):
        correlator = RootCorrelator(
            maintenance_windows=[MaintenanceWindow("bmc-1", 1000, 2000)]
        )
        outside = make_record(1, uptime_seconds=500)
        inside = make_record(
            2, uptime_seconds=1500, sensor_type="Temperature",
            sensor_name="Main Temp", event_type="High",
        )
        later = make_record(
            3, uptime_seconds=2500, sensor_type="Fan",
            sensor_name="Fan 1", event_type="Low Speed",
        )
        self.assertEqual(correlator.ingest(outside).disposition, "opened")
        self.assertEqual(correlator.ingest(inside).disposition, "maintenance")
        self.assertEqual(correlator.ingest(later).disposition, "opened")
        self.assertEqual(len(correlator.root_causes), 2)
        self.assertEqual(len(correlator.correlator.suppressed_records), 1)

    def test_stale_backfill_does_not_create_root(self):
        correlator = RootCorrelator()
        correlator.ingest(make_record(5, uptime_seconds=5000))
        result = correlator.ingest(make_record(
            3, uptime_seconds=200, sensor_name="PSU-Old",
        ))
        self.assertEqual(result.disposition, "stale")
        self.assertEqual(len(correlator.root_causes), 1)
        self.assertEqual(len(correlator.correlator.stale_records), 1)


if __name__ == "__main__":
    unittest.main()
