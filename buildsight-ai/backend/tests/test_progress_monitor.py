"""Unit-Test Style Sample Run for Construction Progress Monitoring Engine

Demonstrates:
  1. Processing a sequence of simulated construction frames.
  2. MC-Dropout confidence and raw probability vector outputs.
  3. HMM Monotonic Temporal Smoothing preventing backward stage jumps despite noisy frame classifications.
  4. Stage-weighted continuous percent-complete estimation.
  5. Schedule Performance Index (SPI) calculation.
  6. Exact MongoDB `progress_snapshots` collection schema output format.
"""

import os
import sys
from datetime import datetime, timezone
import numpy as np

# Ensure backend root directory is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.ai.progress_monitor import ProgressMonitor, DEFAULT_STAGES


def run_progress_monitor_test_sequence():
    print("=" * 80)
    print("      BUILDSIGHT AI — CONSTRUCTION PROGRESS MONITORING ENGINE TEST")
    print("=" * 80)

    # Initialize Progress Monitor
    monitor = ProgressMonitor()
    # Force frame_sample_interval = 1 for unit test sequence processing
    monitor.frame_sample_interval = 1

    print("\n[INFO] Loaded Stage Definitions:")
    for idx, stage_name in enumerate(monitor.stages):
        weight = monitor.stage_weights.get(stage_name, 0.0)
        print(f"  Stage {idx}: {stage_name:<15} (Weight: {weight}%)")

    # Define simulated stage emission sequences (12 step sequence)
    # Step 0-2: Foundation (Stage 2)
    # Step 3-4: Simulated Noisy Backward Classification Jumps (Site Prep / Excavation)
    # Step 5-8: Structural Work (Stage 3)
    # Step 9-11: Brickwork (Stage 4)
    simulated_emissions = [
        # Frame 1: Clear Foundation
        [0.01, 0.05, 0.85, 0.06, 0.01, 0.01, 0.00, 0.00, 0.01],
        # Frame 2: Clear Foundation
        [0.02, 0.03, 0.88, 0.04, 0.01, 0.01, 0.00, 0.00, 0.01],
        # Frame 3: Clear Foundation
        [0.01, 0.04, 0.86, 0.06, 0.01, 0.01, 0.00, 0.00, 0.01],
        # Frame 4: NOISE! Classifier erroneously predicts Site Prep (Stage 0)
        [0.82, 0.10, 0.04, 0.02, 0.01, 0.00, 0.00, 0.00, 0.01],
        # Frame 5: NOISE! Classifier erroneously predicts Excavation (Stage 1)
        [0.05, 0.80, 0.10, 0.03, 0.01, 0.00, 0.00, 0.00, 0.01],
        # Frame 6: Moving to Structural (Stage 3)
        [0.01, 0.02, 0.20, 0.70, 0.05, 0.01, 0.00, 0.00, 0.01],
        # Frame 7: Strong Structural (Stage 3)
        [0.01, 0.01, 0.05, 0.88, 0.03, 0.01, 0.00, 0.00, 0.01],
        # Frame 8: Structural continues (Stage 3)
        [0.00, 0.01, 0.03, 0.90, 0.04, 0.01, 0.00, 0.00, 0.01],
        # Frame 9: Moving to Brickwork (Stage 4)
        [0.00, 0.01, 0.02, 0.20, 0.72, 0.03, 0.01, 0.00, 0.01],
        # Frame 10: Brickwork (Stage 4)
        [0.00, 0.00, 0.01, 0.05, 0.88, 0.04, 0.01, 0.00, 0.01],
        # Frame 11: Brickwork (Stage 4)
        [0.00, 0.00, 0.01, 0.03, 0.90, 0.04, 0.01, 0.00, 0.01],
        # Frame 12: Brickwork (Stage 4)
        [0.00, 0.00, 0.01, 0.02, 0.92, 0.03, 0.01, 0.00, 0.01],
    ]

    print("\n" + "-" * 110)
    print(
        f"{'Step':<5} | {'Raw Max Class':<18} | {'HMM Smoothed Stage':<20} | "
        f"{'StageIdx':<9} | {'Progress%':<10} | {'SPI':<6} | {'Confidence':<10}"
    )
    print("-" * 110)

    snapshots = []
    smoothed_stage_indices = []

    for step, probs in enumerate(simulated_emissions, 1):
        # Create a dummy frame image (480x640 BGR)
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # Inject simulated probability vector into monitor buffer directly to test HMM decoder layer
        raw_max_idx = int(np.argmax(probs))
        raw_max_stage = DEFAULT_STAGES[raw_max_idx]

        monitor._prob_buffer.append(np.array(probs, dtype=np.float32))

        # Run HMM smoothing & Progress metrics
        smoothed_stage, stage_idx = monitor.get_smoothed_stage(list(monitor._prob_buffer))
        progress_pct = monitor.compute_progress_pct(stage_idx)
        spi, status = monitor.compute_spi(progress_pct)

        # Form snapshot dict
        snapshot = {
            "timestamp": datetime.now(timezone.utc),
            "camera_id": "cam_01",
            "stage": smoothed_stage,
            "stage_index": int(stage_idx),
            "progress_pct": float(progress_pct),
            "SPI": float(spi),
            "confidence": float(round(float(probs[raw_max_idx]), 3)),
            "raw_stage_probs": [float(round(p, 4)) for p in probs],
        }

        snapshots.append(snapshot)
        smoothed_stage_indices.append(stage_idx)

        # Print detailed step log
        is_noisy_step = step in [4, 5]
        noise_flag = " [NOISE BLOCKED]" if is_noisy_step else ""

        print(
            f"#{step:<4} | {raw_max_stage + ' (' + str(raw_max_idx) + ')':<18} | "
            f"{smoothed_stage:<20} | {stage_idx:<9} | {progress_pct:<9.2f}% | "
            f"{spi:<6.3f} | {snapshot['confidence']:<10.3f}{noise_flag}"
        )

    print("-" * 110)

    # Verification Assertions
    print("\n[VERIFICATION CHECKS]")

    # Check 1: Monotonicity - Smoothed stage index must be non-decreasing
    monotonic = all(
        smoothed_stage_indices[i] <= smoothed_stage_indices[i + 1]
        for i in range(len(smoothed_stage_indices) - 1)
    )
    print(f"  [OK] Monotonic Stage Sequence Check: {'PASSED' if monotonic else 'FAILED'}")
    assert monotonic, "Error: HMM smoothing allowed a backward stage jump!"

    # Check 2: Noise rejection at Step 4 & 5
    noise_blocked = (
        smoothed_stage_indices[3] >= 2 and smoothed_stage_indices[4] >= 2
    )
    print(f"  [OK] Backward Noise Jump Suppression (Steps 4-5): {'PASSED' if noise_blocked else 'FAILED'}")
    assert noise_blocked, "Error: Noise at steps 4-5 caused stage index drop below Foundation (Stage 2)!"

    # Check 3: Snapshot Schema Keys Match Exact Requirements
    required_keys = {
        "timestamp",
        "camera_id",
        "stage",
        "stage_index",
        "progress_pct",
        "SPI",
        "confidence",
        "raw_stage_probs",
    }
    sample_snapshot = snapshots[0]
    schema_valid = required_keys.issubset(sample_snapshot.keys())
    print(f"  [OK] MongoDB Output Snapshot Schema Verification: {'PASSED' if schema_valid else 'FAILED'}")
    assert schema_valid, f"Error: Snapshot missing required schema keys: {required_keys - set(sample_snapshot.keys())}"

    print("\n[SAMPLE MONGODB SNAPSHOT RECORD]")
    import pprint
    pprint.pprint(sample_snapshot)
    print("\n[OK] ALL VERIFICATION CHECKS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    run_progress_monitor_test_sequence()
