# cython: wraparound=True
"""Raw reference windows for SUPERMIMIC_WBC's exported DeployBlink graph.

Velocities in the archive are deliberately unused: the graph computes central
differences from positions at f..f+K+1, at its fixed 50 Hz control rate.
"""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def _strings(values):
    return [v.decode() if isinstance(v, bytes) else str(v)
            for v in np.asarray(values).reshape(-1)]


class ReferenceMotion:
    """Read a 50 Hz EVT compact archive or prepared root_p/root_quat/q clip."""

    def __init__(self, path, joint_names, goal_frames=10, clip_name=None):
        if goal_frames != 10:
            raise ValueError("This SUPERMIMIC_WBC export requires 10 goal frames")
        self.goal_frames = goal_frames
        with np.load(path, allow_pickle=False) as data:
            if not np.isclose(float(data['fps'].item()), 50.0, rtol=0, atol=1e-6):
                raise ValueError("SUPERMIMIC_WBC reference must be 50 Hz")
            names = _strings(data['joint_names'])
            if len(names) != 29 or len(set(names)) != 29 or set(names) != set(joint_names):
                raise ValueError("Reference joint_names must match all 29 policy joints")
            perm = [names.index(name) for name in joint_names]
            for key, allowed in (
                ('robot', ('evt', 'tiangong_evt2', 'tiangong')),
                ('storage', ('compact_v1',)),
                ('quaternion_order', ('wxyz',)),
                ('root_body', ('pelvis',)),
            ):
                if key in data and str(data[key].item()) not in allowed:
                    raise ValueError(f"Unsupported reference {key}: {data[key]}")
            if 'root_pos' in data and 'rest' in data:
                p, rest = data['root_pos'], data['rest']
                if rest.shape != (len(p), 68):
                    raise ValueError("Invalid compact reference rest shape")
                quat, q = rest[:, :4], rest[:, 4:33]
            else:
                p, quat, q = (data[key] for key in ('root_p', 'root_quat', 'q'))
            total = len(p)
            for key, value, width in (('root_p', p, 3), ('root_quat', quat, 4), ('q', q, 29)):
                if value.shape != (total, width) or not np.isfinite(value).all():
                    raise ValueError(f"Invalid reference {key}")
            if ('starts' in data) != ('lengths' in data) or ('names' in data and 'starts' not in data):
                raise ValueError("Incomplete reference clip metadata")
            if 'starts' in data:
                starts, lengths = data['starts'], data['lengths']
                clips = (_strings(data['names']) if 'names' in data
                         else [f'{Path(path).stem}_{i}' for i in range(len(starts))])
                if (starts.ndim != 1 or lengths.shape != starts.shape or not len(starts)
                        or not np.issubdtype(starts.dtype, np.integer)
                        or not np.issubdtype(lengths.dtype, np.integer)
                        or np.any(lengths < 2) or int(lengths.sum()) != total
                        or not np.array_equal(starts, np.r_[0, np.cumsum(lengths)[:-1]])
                        or len(clips) != len(starts) or len(set(clips)) != len(clips)):
                    raise ValueError("Invalid reference clip boundaries/names")
                if clip_name is None and len(clips) != 1:
                    raise ValueError("Select motion_clip when loading multiple clips")
                if clip_name is not None and clip_name not in clips:
                    raise ValueError(f"Unknown motion_clip {clip_name!r}")
                index = clips.index(clip_name) if clip_name is not None else 0
                start, length = int(starts[index]), int(lengths[index])
                self.name = clips[index]
            else:
                start, length = 0, total
                self.name = _strings(data['name'])[0] if 'name' in data else Path(path).stem
                if clip_name is not None and clip_name != self.name:
                    raise ValueError(f"Unknown motion_clip {clip_name!r}")
            if length < 2:
                raise ValueError("Reference requires at least two frames")
            sl = slice(start, start + length)
            self.root_p = np.asarray(p[sl], dtype=np.float32).copy()
            self.root_quat = np.asarray(quat[sl], dtype=np.float32).copy()
            self.q = np.asarray(q[sl], dtype=np.float32)[:, perm].copy()
        self.length = length
        norms = np.linalg.norm(self.root_quat, axis=1, keepdims=True)
        if not np.allclose(norms, 1, atol=2e-3, rtol=0):
            raise ValueError("Reference contains invalid quaternion norms")
        self.root_quat /= norms
        # Equivalent quaternion signs must remain continuous for graph differences.
        for i in range(1, length):
            if np.dot(self.root_quat[i-1], self.root_quat[i]) < 0:
                self.root_quat[i] *= -1
        self.root_R = Rotation.from_quat(self.root_quat[:, [1, 2, 3, 0]]).as_matrix().astype(np.float32)

    def window(self, frame, frames=None):
        """Frame-major f..f+11 (YAML labels -1..10), clamped within this clip."""
        if not 0 <= frame < self.length:
            raise IndexError(frame)
        indices = np.minimum(frame + np.arange(self.goal_frames + 2 if frames is None else frames), self.length - 1)
        return (self.q[indices].reshape(-1).copy(),
                np.concatenate((self.root_p[indices], self.root_quat[indices]), axis=1).reshape(-1))

    def joint_velocity(self, frame):
        return (self.q[min(frame+1, self.length-1)] - self.q[max(frame-1, 0)]) / 0.04
