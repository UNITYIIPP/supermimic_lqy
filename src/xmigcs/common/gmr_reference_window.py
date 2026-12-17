# cython: wraparound=True
"""Resample shared EVT2 GMR packets without extrapolating future poses."""

from collections import deque

import numpy as np


def rotation(quaternion):
    """Normalized wxyz quaternion(s), local to world."""
    q = np.asarray(quaternion, dtype=np.float32)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if q.shape[-1] != 4 or not np.isfinite(q).all() or np.any(norm < 1e-12):
        raise ValueError("Reference requires finite, nonzero wxyz quaternions")
    w, x, y, z = np.moveaxis(q / norm, -1, 0)
    return np.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                     2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                     2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), axis=-1).reshape(q.shape[:-1]+(3, 3))


def joint_permutation(source_names, policy_names):
    if source_names is None:
        raise ValueError("Reference has no joint_names; configure its source joint order explicitly")
    names = [n.decode() if isinstance(n, bytes) else str(n) for n in source_names]
    if len(names) != 29 or len(set(names)) != 29 or set(names) != set(policy_names):
        raise ValueError("Reference joint_names must match the 29 policy joints")
    return np.array([names.index(n) for n in policy_names])


def reference_frame(pos, quat, v, w, q, qd):
    frame = {key: np.asarray(value, dtype=np.float32).copy()
             for key, value in zip(('pos', 'quat', 'v', 'w', 'q', 'qd'), (pos, quat, v, w, q, qd))}
    for key, width in (('pos', 3), ('quat', 4), ('v', 3), ('w', 3), ('q', 29), ('qd', 29)):
        if frame[key].shape != (width,) or not np.isfinite(frame[key]).all():
            raise ValueError(f"Invalid reference {key}: expected finite ({width},)")
    frame['rot'] = rotation(frame['quat'])
    frame['quat'] /= np.linalg.norm(frame['quat'])
    return frame


def stack_frames(frames):
    return {key: np.stack([f[key] for f in frames]) for key in frames[0]}


class DelayedReferenceWindow:
    """Resample received references at policy dt, retaining current + K future frames.

    Startup repeats the latest sample into missing future slots. No clock-driven
    extrapolation: duplicate/out-of-order timestamps do not advance playback.
    A long interruption freezes the window; recovery appends one new sample and
    restarts the sampling clock, without synthesizing a trajectory across the gap.
    """

    def __init__(self, count, dt=.02, gap_reset_s=.1):
        if count < 1 or not np.isfinite(dt) or dt <= 0 or not np.isfinite(gap_reset_s) or gap_reset_s < dt:
            raise ValueError("Invalid GMR window timing")
        self.count, self.dt, self.gap_reset_s = count, dt, gap_reset_s
        self.clear()

    def clear(self):
        self.frames = deque(maxlen=self.count + 1)
        self._frame_times = deque(maxlen=self.count + 1)
        self.last_time = None
        self.last_frame = None
        self.next_time = None

    @property
    def current_time(self):
        """Timestamp of the current (oldest) resampled frame, not the newest packet."""
        return self._frame_times[0] if self._frame_times else None

    def push(self, timestamp, frame, *, discontinuity=False):
        """Append a packet; an upstream discontinuity starts a new sampling clock."""
        t = float(timestamp)
        if not np.isfinite(t) or (self.last_time is not None and t <= self.last_time + 1e-9):
            return False
        if self.last_time is None or discontinuity or t - self.last_time > self.gap_reset_s:
            self.frames.append({k: v.copy() for k, v in frame.items()})
            self._frame_times.append(t)
            self.next_time = t + self.dt
        else:
            while self.next_time <= t + 1e-9:
                alpha = float(np.clip((self.next_time - self.last_time) / (t - self.last_time), 0., 1.))
                a, b = self.last_frame, frame
                values = {k: (1-alpha)*a[k] + alpha*b[k] for k in ('pos', 'v', 'w', 'q', 'qd')}
                # Quaternion sign continuity is needed for shortest-path nlerp.
                quat_b = b['quat'] if np.dot(a['quat'], b['quat']) >= 0 else -b['quat']
                values['quat'] = (1-alpha)*a['quat'] + alpha*quat_b
                self.frames.append(reference_frame(**values))
                self._frame_times.append(self.next_time)
                self.next_time += self.dt
        self.last_time = t
        self.last_frame = {k: v.copy() for k, v in frame.items()}
        return True

    def window(self):
        if not self.frames:
            return None
        frames = list(self.frames)
        future = frames[1:] + [frames[-1]] * (self.count + 1 - len(frames))
        return frames[0], stack_frames(future), None
