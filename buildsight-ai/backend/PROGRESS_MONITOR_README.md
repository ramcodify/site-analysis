BuildSight AI — Progress Monitoring Integration Guide

This guide explains how to plug the ProgressMonitor module (progress_monitor.py) into video_processor.py cleanly without altering existing YOLO11, ByteTrack, SFace, or PPE compliance logic.


1. Overview of the 4-Layer Architecture

1. Layer 1: Stage Classification
   - EfficientNet-B0 (via timm) fine-tuned on 9 construction stages.
   - MC-Dropout (10 stochastic passes during inference) to compute mean stage probabilities and an uncertainty/confidence score.

2. Layer 2: Temporal Smoothing (Monotonic HMM)
   - Monotonic HMM Viterbi decoder using hmmlearn with a $9 \times 9$ transition matrix $P(\text{stage}_i \to \text{stage}_j) = 0$ for $j < i - 1$.
   - Config-driven window size $N=10$ loaded from config/progress_config.yaml to absorb noisy frame-level drops.

3. Layer 3: Percent-Complete Estimation
   - Continuous site completion percentage calculated from configurable stage weights (summing to 100%).
   - Continuous intra-stage progress calculation based on frame count vs expected stage duration.

4. Layer 4: Schedule Performance Index (SPI)
   - S-curve / linear interpolation of planned progress based on start_date and planned_duration_days.
   - $\text{SPI} = \frac{\text{actual\_progress\_pct}}{\text{planned\_progress\_pct}}$ ($\text{SPI} < 1.0 \Rightarrow \text{BEHIND\_SCHEDULE}$).


2. Quick-Start Integration Steps in video_processor.py

Step A: Import Module & Global Instance
In app/services/video_processor.py:
from app.ai.progress_monitor import progress_monitor

Step B: Initialize in VideoProcessor.__init__ & initialize()
class VideoProcessor:
    def __init__(self):
        ...
        self.progress_monitor = progress_monitor

    def initialize(self) -> dict:
        ...
        self.progress_monitor.load()
        status["progress_monitor"] = True
        return status

Step C: Process Frame in Main Processing Loop
In process_frame(self, frame: np.ndarray, ...):
Process frame through 4-layer progress monitor
snapshot = self.progress_monitor.process_frame(frame, camera_id=self._source)

Broadcast snapshot dict via WebSocket to Frontend Progress Analysis view
asyncio.create_task(
    ws_manager.broadcast_json({
        "type": "progress_snapshot_update",
        "data": snapshot
    })
)


3. MongoDB Collection & Snapshot Schema

Every processed frame generates a snapshot persisted into MongoDB collection progress_snapshots:

{
  "timestamp": "2026-08-27T05:37:18.737526+00:00",
  "camera_id": "cam_01",
  "stage": "Structural",
  "stage_index": 3,
  "progress_pct": 25.11,
  "SPI": 0.892,
  "confidence": 0.88,
  "raw_stage_probs": [0.01, 0.01, 0.05, 0.88, 0.03, 0.01, 0.00, 0.00, 0.01]
}


4. CPU Performance & Frame Sampling Tuning

To maintain high pipeline framerates (15–20 FPS on CPU alongside YOLO11 & SFace):
- Adjust frame_sample_interval in config/progress_config.yaml:
classifier:
  frame_sample_interval: 5  # Evaluates progress model every 5th frame
- Construction stage progress changes slowly across time, so evaluating every 5th frame saves CPU cycles while maintaining sub-second live S-curve chart updates in the frontend.


5. Running the Unit-Test Sample Verification

Execute the standalone unit test script:
python tests/test_progress_monitor.py
This runs a 12-frame sequence with injected noisy classification jumps to verify that the HMM smoothing strictly prevents backward stage jumps and correctly outputs schema-valid MongoDB snapshots.
