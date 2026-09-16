from typing import Optional, List, Tuple, Dict, Any
import math
import logging

from app.config import settings

logger = logging.getLogger(__name__)

RISK_LEVELS = [
    (0,  20,  "SAFE"),
    (21, 40,  "LOW"),
    (41, 60,  "MEDIUM"),
    (61, 80,  "HIGH"),
    (81, 100, "CRITICAL"),
]

DEFAULT_WEIGHTS = {
    "no_helmet":         35.0,
    "no_vest":           20.0,
    "danger_zone":       30.0,
    "unsafe_activity":   25.0,
    "hazard_proximity":  20.0,
    "duration_penalty":  10.0,
    "violation_count":    5.0,
}


class RiskEngine:
    """Enhanced Risk Engine supporting hazard proximity calibration & multi-factor scoring."""

    def __init__(self, pixels_per_meter: Optional[float] = None):
        self.weights = dict(DEFAULT_WEIGHTS)
        self.pixels_per_meter = pixels_per_meter if pixels_per_meter is not None else getattr(settings, "pixels_per_meter", 0.0)

    def calculate_hazard_proximity(
        self,
        worker_bbox: Tuple[float, float, float, float],
        hazard_bboxes: List[Tuple[float, float, float, float]],
    ) -> Dict[str, Any]:
        """
        Calculates spatial proximity between worker and hazards (machinery, vehicles, danger zones).
        Returns proximity metric and explicit measurement classification.
        """
        if not hazard_bboxes or not worker_bbox:
            return {"proximity_value": None, "metric_type": "relative_pixel_distance", "is_hazard_near": False}

        wx1, wy1, wx2, wy2 = worker_bbox
        wcx, wcy = (wx1 + wx2) / 2.0, (wy1 + wy2) / 2.0

        min_pixel_dist = float("inf")
        for hx1, hy1, hx2, hy2 in hazard_bboxes:
            hcx, hcy = (hx1 + hx2) / 2.0, (hy1 + hy2) / 2.0
            dist = math.sqrt((wcx - hcx) ** 2 + (wcy - hcy) ** 2)
            if dist < min_pixel_dist:
                min_pixel_dist = dist

        # Check calibration
        if self.pixels_per_meter > 0.0:
            meters = min_pixel_dist / self.pixels_per_meter
            return {
                "proximity_value": round(meters, 2),
                "metric_type": "calibrated_meters",
                "is_hazard_near": meters <= 2.5,
            }
        else:
            return {
                "proximity_value": round(min_pixel_dist, 1),
                "metric_type": "relative_pixel_distance",
                "is_hazard_near": min_pixel_dist <= 150.0,
            }

    def update_worker_risk(
        self,
        worker,
        in_danger_zone: bool = False,
        unsafe_activity: bool = False,
        hazard_bboxes: Optional[List[Tuple[float, float, float, float]]] = None,
        duration_seconds: float = 0.0,
    ):
        """Compute and attach risk_score / risk_level / risk_factors to worker."""
        score = 0.0
        factors = []

        # 1. PPE Infractions
        if getattr(worker, "helmet", True) is False:
            score += self.weights["no_helmet"]
            factors.append("No helmet detected")
        if getattr(worker, "vest", True) is False:
            score += self.weights["no_vest"]
            factors.append("No safety vest detected")

        # 2. Spatial Danger Zone
        if in_danger_zone:
            score += self.weights["danger_zone"]
            factors.append("Worker in spatial danger zone")

        # 3. Unsafe Activity
        if unsafe_activity:
            score += self.weights["unsafe_activity"]
            factors.append("Unsafe activity detected")

        # 4. Proximity to Machinery / Hazards
        prox_info = self.calculate_hazard_proximity(getattr(worker, "bbox", (0,0,0,0)), hazard_bboxes or [])
        if prox_info["is_hazard_near"]:
            score += self.weights["hazard_proximity"]
            mtype = "calibrated meters" if prox_info["metric_type"] == "calibrated_meters" else "relative pixel distance"
            factors.append(f"Proximity to active machinery ({prox_info['proximity_value']} {mtype})")

        # 5. Duration Weighting (Uncorrected violation persistence)
        if duration_seconds > 10.0:
            dur_bonus = min(self.weights["duration_penalty"], (duration_seconds / 10.0) * 2.5)
            score += dur_bonus
            factors.append(f"Extended violation duration ({int(duration_seconds)}s)")

        # 6. Historical Worker Infraction Frequency
        violation_count = getattr(worker, "violation_count", 0)
        if violation_count > 0:
            penalty = min(violation_count * self.weights["violation_count"], 15.0)
            score += penalty
            if violation_count > 1:
                factors.append(f"{violation_count} historical worker violations")

        score = min(100.0, max(0.0, score))
        worker.risk_score = round(score, 1)
        worker.risk_level = self._score_to_level(score)
        worker.risk_factors = factors
        worker.proximity_metric_type = prox_info["metric_type"]
        worker.hazard_proximity = prox_info["proximity_value"]

    def get_risk_distribution(self, workers) -> dict:
        dist = {"safe": 0, "low": 0, "medium": 0, "high": 0, "critical": 0}
        for w in workers:
            level = getattr(w, "risk_level", "SAFE").lower()
            if level in dist:
                dist[level] += 1
        return dist

    @staticmethod
    def _score_to_level(score: float) -> str:
        for lo, hi, level in RISK_LEVELS:
            if lo <= score <= hi:
                return level
        return "CRITICAL"
