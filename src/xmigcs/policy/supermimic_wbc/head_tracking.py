"""Two position targets outside the 29-action actor, in EVT2 motor order."""
import numpy as np

from xmigcs.common.mimic_runtime import MJ_JOINTS_31

MODEL_LOWER = np.deg2rad([-55., -60.])
MODEL_UPPER = np.deg2rad([15., 60.])


class HeadTracking:
    def __init__(self, cfg, dt):
        self.motors = np.array([MJ_JOINTS_31.index(name) for name in ('head_pitch_joint', 'head_yaw_joint')])
        self.dt = dt
        self.timeout = float(cfg['timeout_s'])
        if not np.isfinite(self.timeout) or not dt <= self.timeout <= .15:
            raise ValueError('head_tracking.timeout_s must be between one tick and 0.15 s')
        for key in ('lower', 'upper', 'direction', 'max_speed', 'kp', 'kd'):
            values = np.asarray(cfg[key], dtype=float)
            if values.shape != (2,) or not np.isfinite(values).all():
                raise ValueError(f'head_tracking.{key} must contain two finite values')
            setattr(self, key, values)
        if (np.any(self.lower >= self.upper) or np.any(self.lower < MODEL_LOWER)
                or np.any(self.upper > MODEL_UPPER) or np.any(abs(self.direction) != 1)
                or np.any(self.max_speed <= 0) or np.any(self.kp <= 0) or np.any(self.kd < 0)):
            raise ValueError('Invalid EVT2 head limits, directions, speeds or PD gains')
        self.target = None

    def reset(self, rd):
        self.target = None
        rd.wbc_head_active = False
        rd.head_reference = None

    def apply(self, rd, now, body_live):
        rd.wbc_head_active = False
        idx = rd.q_d_.size - rd.motor_num + self.motors
        measured = rd.q_a_[idx]
        feedback = rd.head_feedback_time
        if (feedback is None or not 0 <= now - feedback <= self.timeout or not np.isfinite(measured).all()
                or np.any(measured < MODEL_LOWER) or np.any(measured > MODEL_UPPER)):
            # Never acquire the neck from default zeros or dead feedback.
            self.target = None
            return 'waiting for fresh pitch/yaw feedback'
        ref = rd.head_reference
        live = body_live and ref is not None and 0 <= now - ref[0] <= self.timeout
        if self.target is None:
            if not live:
                return 'waiting for fresh GMR and head references'
            if np.any(measured < self.lower) or np.any(measured > self.upper):
                return 'measured position outside configured tracking limits'
            self.target = measured.copy()
        if live:
            goal = np.clip(self.direction * ref[2:], self.lower, self.upper)
            step = self.max_speed * self.dt
            self.target += np.clip(goal - self.target, -step, step)
        # On reference loss hold the last bounded command while feedback is valid.
        rd.q_d_[idx] = self.target
        rd.q_dot_d_[idx] = rd.tau_d_[idx] = 0.
        rd.joint_kp_p_[self.motors] = self.kp
        rd.joint_kd_p_[self.motors] = self.kd
        rd.wbc_head_active = True
        return 'tracking' if live else 'holding last target: GMR or head reference expired'
