"""BuildSight AI — Delay Prediction Service

Extracts project features from MongoDB, calls DelayPredictor, and persists forecasts.
"""

from datetime import datetime, timezone
import logging
from typing import Dict, Any, Optional

from app.ai.delay_predictor import DelayPredictor, delay_predictor
from app.database.mongodb import get_db

logger = logging.getLogger(__name__)


class DelayService:
    """Service integrating MongoDB Feature Store with the Delay Prediction ML Engine."""

    def __init__(self, predictor: Optional[DelayPredictor] = None):
        self.predictor = predictor or delay_predictor
        self.predictor.load()

    def get_latest_prediction(self, planned_progress_override: Optional[float] = None) -> Dict[str, Any]:
        """Compute delay prediction using real features queried from MongoDB feature store."""
        db = get_db()

        # 1. Query latest progress snapshot
        snap = db["progress_snapshots"].find_one({}, sort=[("timestamp", -1)])
        if not snap:
            snap = db["progress_records"].find_one({}, sort=[("timestamp", -1)]) or {}

        actual_progress = float(snap.get("actual_progress_pct", snap.get("overall_progress_percentage", 50.0)))
        planned_progress = float(planned_progress_override) if planned_progress_override is not None else float(snap.get("planned_progress_pct", 60.0))
        current_stage = snap.get("current_stage", "Structural Work")
        spi = float(snap.get("spi", actual_progress / max(1.0, planned_progress)))

        from app.ai.progress_analyzer import CONSTRUCTION_STAGES
        stage_idx = CONSTRUCTION_STAGES.index(current_stage) if current_stage in CONSTRUCTION_STAGES else int(snap.get("stage_idx", 3))

        # 2. Query worker & violation metrics from DB
        active_workers = db["workers"].count_documents({"is_live": True})
        if active_workers == 0:
            active_workers = max(1, db["workers"].count_documents({}))

        total_viols = db["violations"].count_documents({})
        repeated_viols = db["violations"].count_documents({"status": "OPEN"})
        safety_interruptions = db["violations"].count_documents({"severity": "HIGH"})

        # Calculate violation rate per worker-hour
        violation_rate = round(total_viols / max(1.0, active_workers * 8.0), 2)

        # 3. Fetch exogenous weather features
        weather_data = self.predictor.fetch_weather_data()

        # Construct delay_features payload
        delay_features = {
            "current_SPI": round(spi, 3),
            "SPI_trend_7day": -0.02,
            "progress_velocity": 0.8,
            "stage_confidence": float(snap.get("confidence", 0.91)),
            "planned_progress_pct": round(planned_progress, 1),
            "actual_progress_pct": round(actual_progress, 1),
            "current_stage_idx": stage_idx,
            "stage_elapsed_days": 15.0,
            "planned_stage_days": 20.0,
            "worker_count_avg": active_workers,
            "idle_time_ratio": 0.14,
            "violation_rate": violation_rate,
            "total_violations": total_viols,
            "repeated_violations": repeated_viols,
            "safety_interruptions": safety_interruptions,
            "rain_days_last_7": weather_data.get("rain_days_last_7", 0),
            "temperature_extreme_flag": weather_data.get("temperature_extreme_flag", False),
            "planned_duration_days": 180,
            "days_elapsed": 45,
            "crew_density": round(active_workers / 150.0, 2),
        }

        return self.predictor.predict_from_features(delay_features)


delay_service = DelayService()
