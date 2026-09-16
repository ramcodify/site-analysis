"""BuildSight AI — Construction Progress Monitoring Module Top-Level Exporter"""

from app.ai.progress_monitor import ProgressMonitor, progress_monitor

__all__ = ["ProgressMonitor", "progress_monitor"]

if __name__ == "__main__":
    import sys
    import numpy as np

    print("Running ProgressMonitor self-check...")
    pm = ProgressMonitor()
    dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    snapshot = pm.process_frame(dummy_frame, camera_id="cam_test")
    print("\nSnapshot Result:")
    for k, v in snapshot.items():
        print(f"  {k}: {v}")
