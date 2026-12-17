"""Build DeployBlink's current + 11 future samples from the shared GMR stream."""

import numpy as np

from xmigcs.common.gmr_reference import GMRReference
from xmigcs.common.gmr_reference_window import DelayedReferenceWindow


class GMRMotion:
    def __init__(self, robot_data, source_joints, policy_joints, dt, gap_reset_s, future_count=11):
        self._source = GMRReference(robot_data, source_joints, policy_joints, dt, gap_reset_s)
        self._window = DelayedReferenceWindow(future_count, dt, self._source.gap_reset_s)

    def clear(self):
        self._source.clear()
        self._window.clear()

    def stalled(self, now):
        return self._source.stalled(now)

    def collect(self, now):
        """Accept new samples and report when the interpolation window restarts."""
        was_stalled = self.stalled(now)
        self._source.collect(now)
        stamp, frame, _ = self._source.sample()
        previous = self._window.last_time
        if self.stalled(now):
            # The newest valid sample can fall between resampling ticks. Seed
            # one frame so window() repeats it in every slot without advancing time.
            if stamp is not None and self._window.current_time != stamp:
                self._window.clear()
                self._window.push(stamp, frame)
            return False
        if stamp is None or (previous is not None and stamp <= previous + 1e-9):
            return False
        resumed = previous is not None and (was_stalled or stamp - previous > self._window.gap_reset_s)
        if resumed:
            self._window.clear()  # Don't differentiate poses across the interruption.
        self._window.push(stamp, frame)
        return resumed

    @property
    def current(self):
        return self._window.frames[0] if self._window.frames else None

    @property
    def current_time(self):
        return self._window.current_time

    @property
    def has_next(self):
        return len(self._window.frames) > 1

    def window(self):
        current, future, _ = self._window.window()
        q = np.vstack((current['q'], future['q']))
        pos = np.vstack((current['pos'], future['pos']))
        quat = np.vstack((current['quat'], future['quat']))
        # The ONNX uses adjacent quaternion samples to compute angular velocities.
        for i in range(1, len(quat)):
            if np.dot(quat[i - 1], quat[i]) < 0:
                quat[i] *= -1
        return q.reshape(-1), np.concatenate((pos, quat), axis=1).reshape(-1)
