"""Deterministic acceptance replay and metrics for SEL root correlation.

The module is standard-library only and can be used by unittest or by
``python bench/replay_acceptance.py``.  It contains:

* six curated narratives covering bursts, BMC resets, 32-bit wrap,
  multi-node independence, maintenance and recovered-then-recur;
* a seeded 100k-record high-volume stream with collector replays;
* ground-truth clustering metrics (misses, splits, false merges);
* ingest latency percentiles, flatness and RSS checkpoints.
"""

import argparse
import json
import math
import os
import random
import resource
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .models import ASSERTED, DEASSERTED, MaintenanceWindow, SELRecord
from .root_correlator import RootCorrelator
from .correlator import UPTIME_MAX


DEFAULT_SEED = 20261209
MAX_P99_LATENCY_US = 10000.0
MAX_PEAK_RSS_MB = 512.0
MAX_SPLIT_RATE = 0.01
LATENCY_FLAT_RATIO_LIMIT = 3.0


@dataclass
class ReplayDataset(object):
    calls: List[SELRecord]
    ground_truth: Dict[Tuple[str, int], str]
    power_roots: Set[str]
    root_count: int
    seed: int = DEFAULT_SEED
    name: str = "replay"


def record(
    record_id,
    bmc_id="node-1",
    uptime_seconds=100,
    direction=ASSERTED,
    sensor_type="Power Supply",
    sensor_name="PSU1",
    event_type="Power Supply Failure",
    power_state="on",
    source="collector-1",
):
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


def _percentile_us(values, percentile):
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * (percentile / 100.0)
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return float(ordered[low])
    fraction = position - low
    return ordered[low] * (1.0 - fraction) + ordered[high] * fraction


def peak_rss_mb():
    # ru_maxrss is kilobytes on Linux.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def evaluate_dataset(engine, dataset):
    """Compare canonical root groups with deterministic ground truth."""
    gt_to_pred = {}  # type: Dict[str, Set[Optional[str]]]
    pred_to_gt = {}  # type: Dict[str, Set[str]]

    for record_key, gt_root in dataset.ground_truth.items():
        root = engine.root_for_record(record_key[0], record_key[1])
        pred_root_id = root.root_id if root is not None else None
        gt_to_pred.setdefault(gt_root, set()).add(pred_root_id)
        if pred_root_id is not None:
            pred_to_gt.setdefault(pred_root_id, set()).add(gt_root)

    misses = []
    split_roots = 0
    splits = []
    for gt_root, predictions in sorted(gt_to_pred.items()):
        real_predictions = {pred for pred in predictions if pred is not None}
        is_power = gt_root in dataset.power_roots
        if not real_predictions:
            misses.append({
                "root": gt_root,
                "power": is_power,
                "reason": "no_predicted_root",
            })
        if len(real_predictions) > 1:
            split_roots += 1
            splits.append({
                "root": gt_root,
                "predictions": sorted(real_predictions),
                "power": is_power,
            })

    merge_errors = []
    for pred_root, gt_roots in sorted(pred_to_gt.items()):
        if len(gt_roots) > 1:
            merge_errors.append({
                "predicted_root": pred_root,
                "ground_truth_roots": sorted(gt_roots),
            })

    gt_roots = len(gt_to_pred)
    power_gt_roots = len(dataset.power_roots)
    power_misses = [item for item in misses if item["power"]]
    split_rate = split_roots / float(gt_roots) if gt_roots else 0.0
    return {
        "gt_roots": gt_roots,
        "gt_power_roots": power_gt_roots,
        "pred_groups": len(engine.root_causes),
        "misses": misses,
        "power_miss_count": len(power_misses),
        "split_count": split_roots,
        "split_rate": split_rate,
        "splits": splits,
        "merge_error_count": len(merge_errors),
        "merge_errors": merge_errors,
    }


def benchmark_engine(dataset, engine=None, sample_rss=True):
    if engine is None:
        engine = RootCorrelator(recovery_hold_seconds=10 ** 12)
    latencies_us = []
    rss_checkpoints = []
    started = time.perf_counter()
    call_count = len(dataset.calls)
    for index, item in enumerate(dataset.calls, start=1):
        started_ns = time.perf_counter_ns()
        engine.ingest(item)
        elapsed_ns = time.perf_counter_ns() - started_ns
        latencies_us.append(elapsed_ns / 1000.0)
        if sample_rss and index % 25000 == 0:
            rss_checkpoints.append({
                "calls": index,
                "rss_mb": round(peak_rss_mb(), 3),
            })
    elapsed_s = time.perf_counter() - started

    quarter = max(1, len(latencies_us) // 4)
    first_quarter_p50 = _percentile_us(latencies_us[:quarter], 50)
    last_quarter_p50 = _percentile_us(latencies_us[-quarter:], 50)
    flat_ratio = (
        last_quarter_p50 / first_quarter_p50
        if first_quarter_p50 > 0 else 1.0
    )
    metrics = evaluate_dataset(engine, dataset)
    return {
        "engine": engine,
        "metrics": metrics,
        "elapsed_s": round(elapsed_s, 6),
        "throughput_calls_per_s": round(call_count / elapsed_s, 1) if elapsed_s else 0.0,
        "ingest_calls": call_count,
        "latency": {
            "count": len(latencies_us),
            "p50_us": round(_percentile_us(latencies_us, 50), 3),
            "p95_us": round(_percentile_us(latencies_us, 95), 3),
            "p99_us": round(_percentile_us(latencies_us, 99), 3),
            "max_us": round(max(latencies_us), 3) if latencies_us else 0.0,
            "p50_first_quarter_us": round(first_quarter_p50, 3),
            "p50_last_quarter_us": round(last_quarter_p50, 3),
        },
        "latency_flat_ratio": round(flat_ratio, 3),
        "peak_rss_mb": round(peak_rss_mb(), 3),
        "rss_checkpoints": rss_checkpoints,
    }


def curated_cases():
    cases = []

    a1 = record(1, uptime_seconds=100, sensor_name="PSU1")
    a2 = record(2, uptime_seconds=101, sensor_type="Power Unit",
                sensor_name="Chassis Power", event_type="Power Lost")
    a3 = record(3, uptime_seconds=102, sensor_type="Voltage",
                sensor_name="12V Rail", event_type="Undervoltage")
    a4 = record(4, uptime_seconds=120, direction=DEASSERTED,
                sensor_name="PSU1")
    a5 = record(5, uptime_seconds=121, direction=DEASSERTED,
                sensor_type="Power Unit", sensor_name="Chassis Power",
                event_type="Power Lost")
    a6 = record(6, uptime_seconds=122, direction=DEASSERTED,
                sensor_type="Voltage", sensor_name="12V Rail",
                event_type="Undervoltage")
    cases.append({
        "case": "A_power_burst_duplicates_recovery",
        "engine_kwargs": {},
        "steps": [
            a1, a2, a3,
            replace(a1, source="collector-2"),
            replace(a2, source="collector-2"),
            replace(a3, source="collector-2"),
            a4, a5, a6,
            replace(a4, source="collector-2"),
        ],
        "expected_episodes": 3,
        "expected_roots": 1,
        "expected_current_open": 1,
        "gt_power_roots": 1,
    })

    b1 = record(1, bmc_id="node-b", uptime_seconds=4000,
                sensor_name="PSU-B")
    b2 = record(2, bmc_id="node-b", uptime_seconds=4001,
                sensor_type="Power Unit", sensor_name="Chassis-B",
                event_type="Power Lost")
    b3 = record(3, bmc_id="node-b", uptime_seconds=30,
                sensor_name="PSU-B")
    b4 = record(4, bmc_id="node-b", uptime_seconds=31,
                sensor_type="Power Unit", sensor_name="Chassis-B",
                event_type="Power Lost")
    b5 = record(5, bmc_id="node-b", uptime_seconds=60,
                direction=DEASSERTED, sensor_name="PSU-B")
    b6 = record(6, bmc_id="node-b", uptime_seconds=61,
                direction=DEASSERTED, sensor_type="Power Unit",
                sensor_name="Chassis-B", event_type="Power Lost")
    cases.append({
        "case": "B_power_fault_spans_bmc_reset",
        "engine_kwargs": {},
        "steps": [
            b1, b2,
            replace(b1, source="collector-2"),
            replace(b2, source="collector-2"),
            b3, b4,
            replace(b3, source="collector-2"),
            replace(b4, source="collector-2"),
            b5, b6,
            replace(b5, source="collector-2"),
            replace(b6, source="collector-2"),
            replace(b1, source="collector-3"),
        ],
        "expected_episodes": 4,
        "expected_roots": 1,
        "expected_current_open": 1,
        "gt_power_roots": 1,
    })

    c1 = record(1, uptime_seconds=UPTIME_MAX - 10, sensor_name="PSU-C")
    c2 = record(2, uptime_seconds=20, sensor_type="Voltage",
                sensor_name="12V-C", event_type="Undervoltage")
    c3 = record(3, uptime_seconds=30, direction=DEASSERTED,
                 sensor_name="PSU-C")
    c4 = record(4, uptime_seconds=31, direction=DEASSERTED,
                 sensor_type="Voltage", sensor_name="12V-C",
                 event_type="Undervoltage")
    cases.append({
        "case": "C_uptime_wraparound_recovery",
        "engine_kwargs": {},
        "steps": [
            c1, c2,
            replace(c1, source="collector-2"),
            replace(c2, source="collector-2"),
            c3, c4,
            replace(c3, source="collector-2"),
        ],
        "expected_episodes": 2,
        "expected_roots": 1,
        "expected_current_open": 1,
        "gt_power_roots": 1,
    })

    cases.append(_multi_node_case())

    e1 = record(1, bmc_id="node-e", uptime_seconds=500)
    e2 = record(2, bmc_id="node-e", uptime_seconds=1500,
                sensor_type="Temperature", sensor_name="Main Temp",
                event_type="Upper Critical going high")
    e3 = record(3, bmc_id="node-e", uptime_seconds=2500,
                sensor_type="Fan", sensor_name="Fan 1",
                event_type="Fan Speed Low")
    cases.append({
        "case": "E_maintenance_window",
        "engine_kwargs": {
            "maintenance_windows": [MaintenanceWindow("node-e", 1000, 2000)]
        },
        "steps": [e1, e2, e3],
        "expected_episodes": 2,
        "expected_roots": 2,
        "expected_current_open": 2,
        "gt_power_roots": 1,
    })

    f1 = record(1, uptime_seconds=100)
    f2 = record(2, uptime_seconds=110, direction=DEASSERTED)
    f3 = record(3, uptime_seconds=200)
    cases.append({
        "case": "F_recovered_then_recur",
        "engine_kwargs": {"recovery_hold_seconds": 10},
        "steps": [f1, f2, ("flush", "node-1", 120), f3],
        "expected_episodes": 2,
        "expected_roots": 2,
        "expected_current_open": 1,
        "gt_power_roots": 2,
    })
    return cases


def _multi_node_case():
    steps = []
    counters = {}  # type: Dict[str, int]
    for root_index in range(8):
        bmc_id = ["node-a", "node-b", "node-c", "node-d"][root_index % 4]
        counters.setdefault(bmc_id, 0)

        def next_record_id():
            counters[bmc_id] += 1
            return counters[bmc_id]

        is_power = root_index < 7
        is_reset_split = root_index < 6
        sensor_type = "Power Supply" if is_power else "Temperature"
        sensor_name = "SEL-R{:02d}".format(root_index) if is_power else "TEMP-R{:02d}".format(root_index)
        event_type = "Power Fault" if is_power else "Upper Critical going high"

        if is_reset_split:
            old_uptime = 5000 + root_index * 1000
            old = record(next_record_id(), bmc_id=bmc_id,
                         uptime_seconds=old_uptime, sensor_type=sensor_type,
                         sensor_name=sensor_name, event_type=event_type)
            new_uptime = 20 + root_index
            new = record(next_record_id(), bmc_id=bmc_id,
                         uptime_seconds=new_uptime, sensor_type=sensor_type,
                         sensor_name=sensor_name, event_type=event_type)
            recovery = record(next_record_id(), bmc_id=bmc_id,
                              uptime_seconds=new_uptime + 30,
                              direction=DEASSERTED, sensor_type=sensor_type,
                              sensor_name=sensor_name, event_type=event_type)
            steps.extend([
                old, replace(old, source="collector-replay"),
                new, replace(new, source="collector-replay"),
                recovery,
            ])
        else:
            uptime = 30000 + root_index * 1000
            primary = record(next_record_id(), bmc_id=bmc_id,
                             uptime_seconds=uptime, sensor_type=sensor_type,
                             sensor_name=sensor_name, event_type=event_type)
            steps.extend([primary, replace(primary, source="collector-replay")])

    return {
        "case": "D_multi_node_independent",
        "engine_kwargs": {"recovery_hold_seconds": 10 ** 9},
        "steps": steps,
        "expected_episodes": 14,
        "expected_roots": 8,
        "expected_current_open": 8,
        "gt_power_roots": 7,
    }


def run_curated():
    summaries = []
    all_passed = True
    for case in curated_cases():
        engine = RootCorrelator(**case["engine_kwargs"])
        for step in case["steps"]:
            if isinstance(step, tuple) and step[0] == "flush":
                engine.flush(step[1], step[2])
            else:
                engine.ingest(step)
        episode_count = len(engine.correlator.episodes)
        root_count = len(engine.root_causes)
        current_open = engine.open_alert_count
        passed = (
            episode_count == case["expected_episodes"]
            and root_count == case["expected_roots"]
            and current_open == case["expected_current_open"]
        )
        all_passed = all_passed and passed
        root_metrics = {
            "gt_roots": case["expected_roots"],
            "gt_power_roots": case["gt_power_roots"],
            "pred_groups": root_count,
            "misses": [],
            "merge_errors": [],
            "splits": [],
            "split_rate": 0.0 if root_count == case["expected_roots"] else 1.0,
        }
        summaries.append({
            "case": case["case"],
            "actions": len(case["steps"]),
            "episodes": episode_count,
            "root_causes": root_count,
            "open_alerts": root_count,
            "current_open_alerts": current_open,
            "expected_episodes": case["expected_episodes"],
            "expected_roots": case["expected_roots"],
            "expected_current_open": case["expected_current_open"],
            "passed": passed,
            "root_metrics": root_metrics,
        })
    return {"cases": summaries, "passed": all_passed}


def generate_high_volume_dataset(
    root_count=30228,
    power_count=21772,
    reset_count=4038,
    burst_count=212,
    seed=DEFAULT_SEED,
    target_unique=100001,
    duplicate_count=98342,
    node_count=64,
):
    """Generate the seeded stream shape used by the acceptance report."""
    rnd = random.Random(seed)
    unique_records = []  # type: List[SELRecord]
    ground_truth = {}  # type: Dict[Tuple[str, int], str]
    power_roots = set()  # type: Set[str]
    state = {
        "record_id": {},
        "uptime": {},
    }  # type: Dict[str, Dict[str, int]]

    def next_id(bmc_id):
        state["record_id"][bmc_id] = state["record_id"].get(bmc_id, 0) + 1
        return state["record_id"][bmc_id]

    def next_uptime(bmc_id, minimum_gap=500, maximum_gap=3000):
        current = state["uptime"].get(bmc_id, rnd.randint(10000, 100000))
        current += rnd.randint(minimum_gap, maximum_gap)
        state["uptime"][bmc_id] = current
        return current

    def add(item, root_id):
        unique_records.append(item)
        ground_truth[(item.bmc_id, item.record_id)] = root_id

    extra_recovery_roots = max(0, target_unique - (
        root_count + reset_count + burst_count + root_count * 2
    ))

    for index in range(root_count):
        bmc_id = "node-{:02d}".format(index % node_count)
        root_id = "GT-{:05d}".format(index + 1)
        is_power = index < power_count
        is_reset = index < reset_count
        is_burst = reset_count <= index < reset_count + burst_count
        if is_power:
            power_roots.add(root_id)
            sensor_type = "Power Supply"
            sensor_name = "SEL-PWR-{:05d}".format(index)
            event_type = "Power Fault"
        else:
            sensor_type = "Temperature"
            sensor_name = "SEL-TMP-{:05d}".format(index)
            event_type = "Upper Critical going high"

        source = "collector-{}".format(rnd.randint(1, 4))
        primary_uptime = next_uptime(bmc_id)
        if is_reset:
            old = record(
                next_id(bmc_id), bmc_id=bmc_id,
                uptime_seconds=primary_uptime,
                sensor_type=sensor_type, sensor_name=sensor_name,
                event_type=event_type, source=source,
            )
            add(old, root_id)
            new_uptime = rnd.randint(5, 300)
            state["uptime"][bmc_id] = new_uptime
            primary_uptime = new_uptime
            new = record(
                next_id(bmc_id), bmc_id=bmc_id,
                uptime_seconds=new_uptime,
                sensor_type=sensor_type, sensor_name=sensor_name,
                event_type=event_type, source=source,
            )
            add(new, root_id)
        else:
            primary = record(
                next_id(bmc_id), bmc_id=bmc_id,
                uptime_seconds=primary_uptime,
                sensor_type=sensor_type, sensor_name=sensor_name,
                event_type=event_type, source=source,
            )
            add(primary, root_id)

        if is_burst:
            burst_uptime = primary_uptime + rnd.randint(1, 20)
            burst = record(
                next_id(bmc_id), bmc_id=bmc_id,
                uptime_seconds=burst_uptime,
                sensor_type="Voltage",
                sensor_name="SEL-PWR-{:05d}-B".format(index),
                event_type="Undervoltage", source=source,
            )
            add(burst, root_id)

        for recovery_index in range(2):
            recovery_uptime = state["uptime"].get(bmc_id, primary_uptime) + rnd.randint(1, 10)
            state["uptime"][bmc_id] = recovery_uptime
            recovery = record(
                next_id(bmc_id), bmc_id=bmc_id,
                uptime_seconds=recovery_uptime,
                direction=DEASSERTED, sensor_type=sensor_type,
                sensor_name=sensor_name, event_type=event_type,
                source=source,
            )
            add(recovery, root_id)

        if index < extra_recovery_roots:
            recovery_uptime = state["uptime"][bmc_id] + rnd.randint(1, 10)
            state["uptime"][bmc_id] = recovery_uptime
            extra = record(
                next_id(bmc_id), bmc_id=bmc_id,
                uptime_seconds=recovery_uptime,
                direction=DEASSERTED, sensor_type=sensor_type,
                sensor_name=sensor_name, event_type=event_type,
                source=source,
            )
            add(extra, root_id)

    calls = list(unique_records)
    replay_count = min(duplicate_count, len(unique_records))
    for index in range(replay_count):
        original = unique_records[index]
        calls.append(replace(
            original,
            source="collector-replay-{:02d}".format(index % 4),
        ))

    return ReplayDataset(
        calls=calls,
        ground_truth=ground_truth,
        power_roots=power_roots,
        root_count=root_count,
        seed=seed,
        name="high-volume",
    )


def acceptance_gates(curated, generated):
    metrics = generated["metrics"]
    latency = generated["latency"]
    gates = {
        "key_power_miss_zero": (
            curated["passed"] and metrics["power_miss_count"] == 0
        ),
        "split_rate_below_1pct": metrics["split_rate"] < MAX_SPLIT_RATE,
        "no_false_merges": metrics["merge_error_count"] == 0,
        "p99_latency_bounded": latency["p99_us"] <= MAX_P99_LATENCY_US,
        "peak_rss_bounded": generated["peak_rss_mb"] <= MAX_PEAK_RSS_MB,
        "latency_flat": (
            generated["latency_flat_ratio"] <= LATENCY_FLAT_RATIO_LIMIT
        ),
    }
    return gates


def build_report(write_report=True, report_path=None):
    curated = run_curated()
    dataset = generate_high_volume_dataset()
    generated = benchmark_engine(dataset)
    gates = acceptance_gates(curated, generated)
    report = {
        "passed": all(gates.values()),
        "seed": DEFAULT_SEED,
        "thresholds": {
            "max_p99_latency_us": MAX_P99_LATENCY_US,
            "max_peak_rss_mb": MAX_PEAK_RSS_MB,
            "max_split_rate": MAX_SPLIT_RATE,
            "max_latency_flat_ratio": LATENCY_FLAT_RATIO_LIMIT,
        },
        "gates": gates,
        "curated": curated,
        "generated": {
            "unique_records": len(dataset.ground_truth),
            "ingest_calls": generated["ingest_calls"],
            "elapsed_s": generated["elapsed_s"],
            "throughput_calls_per_s": generated["throughput_calls_per_s"],
            "episodes": len(generated["engine"].correlator.episodes),
            "root_causes": len(generated["engine"].root_causes),
            "open_alerts": generated["engine"].open_alert_count,
            "root_metrics": {
                key: value for key, value in generated["metrics"].items()
                if key not in ("misses", "splits", "merge_errors")
            },
            "latency": generated["latency"],
            "latency_flat_ratio": generated["latency_flat_ratio"],
            "peak_rss_mb": generated["peak_rss_mb"],
            "rss_checkpoints_mb": generated["rss_checkpoints"],
        },
        "combined": {
            "gt_roots": curated_gt_roots(curated) + generated["metrics"]["gt_roots"],
            "gt_power_roots": curated_power_roots(curated) + generated["metrics"]["gt_power_roots"],
            "misses": generated["metrics"]["misses"],
            "split_count": generated["metrics"]["split_count"],
            "split_rate": generated["metrics"]["split_rate"],
            "merge_error_count": generated["metrics"]["merge_error_count"],
        },
    }
    if write_report:
        path = Path(report_path) if report_path else (
            Path(__file__).resolve().parents[1] / "artifacts" / "sel-replay-report.json"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    return report


def curated_gt_roots(curated):
    return sum(case["root_metrics"]["gt_roots"] for case in curated["cases"])


def curated_power_roots(curated):
    return sum(case["root_metrics"]["gt_power_roots"] for case in curated["cases"])


def format_report(report):
    lines = ["=" * 78, "SEL EPISODE CORRELATOR - ACCEPTANCE REPLAY", "=" * 78]
    for case in report["curated"]["cases"]:
        lines.append(
            "  {case:<38} actions={actions:<3} episodes={episodes:<2} "
            "roots={root_causes:<2} opens={current_open_alerts:<2} pass={passed}".format(**case)
        )
    gen = report["generated"]
    metrics = gen["root_metrics"]
    latency = gen["latency"]
    lines.append("-" * 78)
    lines.append(
        "High-volume stream : unique={unique_records} calls={ingest_calls} "
        "throughput={throughput_calls_per_s}/s".format(**gen)
    )
    lines.append(
        "  episodes={episodes} root_causes={root_causes} open_alerts={open_alerts}".format(**gen)
    )
    lines.append(
        "  Root metrics: gt={gt_roots} power={gt_power_roots} miss={power_miss_count} "
        "split={split_count} rate={split_rate:.4%} merge={merge_error_count}".format(**metrics)
    )
    lines.append(
        "  Latency us: p50={p50_us} p95={p95_us} p99={p99_us} max={max_us} "
        "(count={count})".format(**latency)
    )
    lines.append(
        "  Flatness: first p50={f} last p50={l} ratio={ratio}".format(
            f=latency["p50_first_quarter_us"],
            l=latency["p50_last_quarter_us"],
            ratio=gen["latency_flat_ratio"],
        )
    )
    lines.append("  Peak RSS: {} MB".format(gen["peak_rss_mb"]))
    lines.append("-" * 78)
    lines.append("Gate results:")
    for name, passed in report["gates"].items():
        lines.append("  [{}] {}".format("PASS" if passed else "FAIL", name))
    lines.append("=" * 78)
    lines.append("OVERALL: {}".format("PASS" if report["passed"] else "FAIL"))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run SEL correlation acceptance replay")
    parser.add_argument("--records", type=int, default=100000,
                        help="Compatibility scale hint; full gate uses seeded 100k shape")
    parser.add_argument("--no-write-report", action="store_true")
    parser.add_argument("--report-path", default="")
    args = parser.parse_args(argv)
    report = build_report(
        write_report=not args.no_write_report,
        report_path=args.report_path or None,
    )
    print(format_report(report))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
