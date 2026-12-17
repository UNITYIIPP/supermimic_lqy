"""PlotJuggler-compatible ZMQ JSON telemetry publisher.

PlotJuggler: Streaming -> ZMQ Subscriber -> JSON, connect to tcp://<host>:<port>.
Each message is a JSON object with a numeric ``timestamp`` field and nested series.
"""
from __future__ import annotations

import json
import time
from typing import Any, Dict, Mapping, Optional, Sequence

from xmigcs.utils.logging_utils import get_logger

_logger = get_logger(__name__)


class PlotJugglerZmqPublisher:
    """Lightweight PUB socket that streams PlotJuggler JSON timeseries."""

    def __init__(
        self,
        bind: str = "tcp://0.0.0.0:9872",
        topic: str = "",
        enabled: bool = True,
    ):
        self.bind = bind
        self.topic = topic or ""
        self.enabled = enabled
        self._context = None
        self._socket = None
        self._zmq = None
        self._start_monotonic = time.monotonic()

        if not self.enabled:
            return

        try:
            import zmq
        except ImportError as exc:
            raise RuntimeError(
                "zmq_telemetry.enabled=true but pyzmq is not installed; "
                "run: pip install pyzmq"
            ) from exc

        self._zmq = zmq
        self._context = zmq.Context.instance()
        self._socket = self._context.socket(zmq.PUB)
        self._socket.setsockopt(zmq.SNDHWM, 32)
        self._socket.bind(self.bind)
        _logger.info(
            "[PlotJugglerZmqPublisher] bound %s topic=%r",
            self.bind,
            self.topic,
        )

    @staticmethod
    def _named_series(
        names: Sequence[str],
        values: Sequence[float],
    ) -> Dict[str, float]:
        return {str(name): float(value) for name, value in zip(names, values)}

    @classmethod
    def build_motion_command_payload(
        cls,
        *,
        joint_names: Sequence[str],
        command_joint_pos: Sequence[float],
        command_joint_vel: Sequence[float],
        anchor_pos_w: Optional[Sequence[float]] = None,
        anchor_quat_w: Optional[Sequence[float]] = None,
        counter_step: int = 0,
        ref_source: str = "gmr",
        ref_fresh: bool = True,
        robot_time: float = 0.0,
        extra: Optional[Mapping[str, Any]] = None,
        timestamp: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Build PlotJuggler JSON for teleop motion command (policy cmd58 input)."""
        if timestamp is None:
            timestamp = time.monotonic()

        payload: Dict[str, Any] = {
            "timestamp": float(timestamp),
            "meta": {
                "counter_step": int(counter_step),
                "ref_source": str(ref_source),
                "ref_fresh": bool(ref_fresh),
                "robot_time": float(robot_time),
            },
            "motion_cmd": {},
        }

        motion_cmd = payload["motion_cmd"]
        motion_cmd["joint_pos"] = cls._named_series(joint_names, command_joint_pos)
        motion_cmd["joint_vel"] = cls._named_series(joint_names, command_joint_vel)

        if anchor_pos_w is not None and len(anchor_pos_w) >= 3:
            motion_cmd["anchor_pos_w"] = {
                "x": float(anchor_pos_w[0]),
                "y": float(anchor_pos_w[1]),
                "z": float(anchor_pos_w[2]),
            }
        if anchor_quat_w is not None and len(anchor_quat_w) >= 4:
            motion_cmd["anchor_quat_w"] = {
                "w": float(anchor_quat_w[0]),
                "x": float(anchor_quat_w[1]),
                "y": float(anchor_quat_w[2]),
                "z": float(anchor_quat_w[3]),
            }

        if extra:
            payload["extra"] = dict(extra)

        return payload

    def publish(self, payload: Mapping[str, Any]) -> None:
        if not self.enabled or self._socket is None:
            return
        message = json.dumps(payload, separators=(",", ":"))
        if self.topic:
            self._socket.send_string(self.topic, flags=self._zmq.SNDMORE)
            self._socket.send_string(message)
        else:
            self._socket.send_string(message)

    def close(self) -> None:
        if self._socket is not None:
            self._socket.close(linger=0)
            self._socket = None
        self.enabled = False
