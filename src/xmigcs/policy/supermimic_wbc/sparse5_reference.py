"""Convert EVT reference joints and pelvis poses to DeploySparse5 world poses."""
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation


class Sparse5Reference:
    bodies = ('pelvis', 'waist_pitch_link', 'wrist_roll_l_link', 'wrist_roll_r_link',
              'ankle_roll_l_link', 'ankle_roll_r_link')

    def __init__(self, joint_names):
        urdf = Path(__file__).resolve().parents[2] / 'config/evt2_29.urdf'
        self.model = pin.buildModelFromUrdf(str(urdf))
        self.data = self.model.createData()
        if self.model.nq != 29 or set(self.model.names[1:]) != set(joint_names):
            raise ValueError('Sparse5 FK joint names must match the EVT reference')
        self.q_indices = [self.model.joints[self.model.getJointId(n)].idx_q for n in joint_names]
        self.frame_ids = [self.model.getFrameId(n, pin.FrameType.BODY) for n in self.bodies]
        if any(i >= self.model.nframes for i in self.frame_ids):
            raise ValueError('Missing sparse5 body frame in EVT URDF')

    def poses(self, joints, roots):
        q = joints.reshape(-1, 29)
        root = roots.reshape(len(q), 7)
        root_rotation = Rotation.from_quat(root[:, [4, 5, 6, 3]]).as_matrix()
        pos = np.empty((len(q), 6, 3))
        rot = np.empty((len(q), 6, 3, 3))
        urdf_q = np.empty(29)
        for t, angles in enumerate(q):
            urdf_q[self.q_indices] = angles
            pin.framesForwardKinematics(self.model, self.data, urdf_q)
            for k, frame_id in enumerate(self.frame_ids):
                frame = self.data.oMf[frame_id]
                pos[t, k] = root[t, :3] + root_rotation[t] @ frame.translation
                rot[t, k] = root_rotation[t] @ frame.rotation
        quat = Rotation.from_matrix(rot.reshape(-1, 3, 3)).as_quat()[:, [3, 0, 1, 2]]
        return np.concatenate((pos, quat.reshape(len(q), 6, 4)), axis=-1).astype(np.float32).ravel()
