"""Read the shared GMR stream without imposing lookahead on causal models."""

import math

import numpy as np

from xmigcs.common.gmr_reference_window import (
    DelayedReferenceWindow, joint_permutation, reference_frame,
)


class GMRReference:
    def __init__(self, robot_data, source_joints, policy_joints, dt, gap_reset_s, future_count=0):
        self._data = robot_data
        self._perm = joint_permutation(source_joints, policy_joints)
        self.gap_reset_s = float(gap_reset_s)
        if not math.isfinite(self.gap_reset_s) or self.gap_reset_s < dt:
            raise ValueError("gmr_gap_reset_s must be finite and at least the SuperMimic policy period")
        self._window = DelayedReferenceWindow(future_count, dt, self.gap_reset_s) if future_count else None
        self.clear()

    def clear(self):
        self.latest = None
        self._sample_time = None
        self._received_time = None
        self._latest_packet_time = None
        self._resume_at = None
        if self._window is not None:
            self._window.clear()

    def stalled(self, now):
        return self._received_time is None or now - self._received_time > self.gap_reset_s

    def collect(self, now):
        rd = self._data
        try:
            stamp, received = float(rd.ref_sample_time), float(rd.ref_received_time)
        except (TypeError, ValueError, OverflowError):
            return
        if (not math.isfinite(stamp) or not math.isfinite(received)
                or stamp > received + 1e-9 or now - received > self.gap_reset_s
                or (self._latest_packet_time is not None and received < self._latest_packet_time)):
            return
        packet_gap = self._latest_packet_time is not None and received - self._latest_packet_time > self.gap_reset_s
        valid_gap = self._received_time is not None and received - self._received_time > self.gap_reset_s
        if packet_gap or (self._resume_at is None and valid_gap):
            self._resume_at = received
        self._latest_packet_time = received
        if self._sample_time is not None and stamp <= self._sample_time + 1e-9:
            return
        # RobotInterface interpolates two packets. On recovery discard any sample
        # still blending in the pre-gap packet, not just the second interpolation
        # which DelayedReferenceWindow would otherwise perform for actor models.
        if self._resume_at is not None and stamp < self._resume_at - 1e-9:
            return

        def pelvis(value, width):
            # /gmr_info has 24 bodies, with pelvis at 0 (root velocities only).
            return np.asarray(value).reshape(24, width)[0]

        try:
            frame = reference_frame(pelvis(rd.ref_body_pos_w, 3), pelvis(rd.ref_body_quat_w, 4),
                                    pelvis(rd.ref_body_lin_vel_w, 3), pelvis(rd.ref_body_ang_vel_w, 3),
                                    np.asarray(rd.ref_joint_pos).reshape(29)[self._perm],
                                    np.asarray(rd.ref_joint_vel).reshape(29)[self._perm])
        except (TypeError, ValueError, OverflowError):
            # Leave the last valid reference available if a malformed frame arrives.
            return
        if self._window is not None:
            self._window.push(stamp, frame, discontinuity=self._resume_at is not None)
        self.latest = frame
        self._sample_time, self._received_time = stamp, received
        self._resume_at = None

    def sample(self):
        """Return the current timestamp, frame, and optional future window."""
        if self._window is None:
            return self._sample_time, self.latest, None
        window = self._window.window()
        if window is None:
            return None, None, None
        current, future, _ = window
        return self._window.current_time, current, future
