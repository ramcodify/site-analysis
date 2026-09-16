"""BuildSight AI — Abstract Base Interfaces

Provides unified interface contracts for key modular components:
  - BaseDetector: YOLOv12 / YOLO11 object detectors
  - BaseTracker: ByteTrack (Primary) & DeepSORT (Ablation Alternate)
  - BaseVLMClient: Qwen2.5-VL (Primary API) & InternVL3 (Alternate)
  - BaseRetriever: GraphRAG (2-Hop Knowledge Graph) & Flat RAG (Ablation Baseline)
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Tuple, Any, Optional
import numpy as np


class BaseDetector(ABC):
    """Abstract interface for object & PPE detectors."""

    @abstractmethod
    def load(self) -> bool:
        """Initialize and load model weights."""
        pass

    @abstractmethod
    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Run object detection on frame.
        Returns list of dicts: {"bbox": (x1, y1, x2, y2), "class_name": str, "confidence": float, "class_id": int}
        """
        pass

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        pass


class BaseTracker(ABC):
    """Abstract interface for worker multi-object tracking (MOT)."""

    @abstractmethod
    def load(self) -> bool:
        """Initialize tracker."""
        pass

    @abstractmethod
    def track(self, frame: np.ndarray, detections: Optional[List[Dict[str, Any]]] = None) -> List[Any]:
        """
        Update tracking state for frame.
        Returns tracked worker objects with persistent worker_id.
        """
        pass

    @abstractmethod
    def get_metrics(self) -> Dict[str, Any]:
        """Return tracking performance metrics (MOTA, ID switches, latency)."""
        pass


class BaseVLMClient(ABC):
    """Abstract interface for Vision-Language Models (VLM)."""

    @abstractmethod
    def analyze_scene_triphase(
        self,
        frame: np.ndarray,
        worker_crop: Optional[np.ndarray] = None,
        anonymize_faces: bool = True,
    ) -> Dict[str, Any]:
        """
        Executes Tri-Phase Prompting Structure:
          Phase 1: Overall Construction Scene Context
          Phase 2: Worker Activity & Kinematics
          Phase 3: PPE & Behavioral Compliance Detail
        """
        pass


class BaseRetriever(ABC):
    """Abstract interface for regulatory compliance knowledge retrievers."""

    @abstractmethod
    def retrieve_regulations(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Retrieve OSHA 1926 safety regulations matching query."""
        pass

    @abstractmethod
    def get_retrieval_mode(self) -> str:
        """Returns 'GRAPHRAG' or 'FLAT_RAG'."""
        pass
