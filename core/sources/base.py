"""Abstract SensorSource contract matching Task 1 plug-in architecture."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class SensorSource(ABC):
    """Abstract interface separating Task 1 core from sim/gazebo/hw backends."""

    source_name: str = 'base'

    @abstractmethod
    def start(self) -> None:
        """Start background data acquisition."""

    @abstractmethod
    def stop(self) -> None:
        """Stop background data acquisition cleanly."""

    @abstractmethod
    def get_snapshot(self) -> Dict[str, Any]:
        """Return latest JSON-serializable telemetry snapshot."""

    @abstractmethod
    def get_frame_jpeg(self, channel: str) -> Optional[bytes]:
        """Return latest JPEG bytes for 'rgb', 'thermal', or 'depth'."""

    @abstractmethod
    def get_physics_stats(self) -> Dict[str, Any]:
        """Return velocity, active thrust, delta-v, angular momentum, and battery."""

    @abstractmethod
    def get_findings(self) -> List[Dict[str, Any]]:
        """Return detected inspection findings with world 3D coordinates."""

    @abstractmethod
    def send_command(
        self,
        cmd: str,
        actor: str = 'admin',
        waypoint_idx: int = -1,
        reason: str = '',
    ) -> bool:
        """Forward an operator/admin command to the mission controller."""
