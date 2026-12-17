"""Offline tests with the packaged ONNX. No ROS node or hardware transport."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from xmigcs.common.robot_data import RobotData
from xmigcs.common.stdin_keyboard_control import KeyboardController
from xmigcs.FSM.robot_fsm import RobotFSMImpl
from xmigcs.policy.wbc_dou.fsm_wbc_dou import FSMStateWBC_DOU, ROOT, encode_goal


class WbcDouTests(unittest.TestCase):
    def test_template_config_and_control_ticks(self):
        cfg = yaml.safe_load((ROOT/'config/wbc_dou.yaml').read_text())
        template = yaml.safe_load((ROOT.parent/'teleop_yibo/config/teleop_yibo.yaml').read_text())
        self.assertFalse(set(template) - set(cfg))
        self.assertEqual((cfg['physical_dt'], cfg['decimation']), (.02, 1))
        rd = RobotData()
        rd.control_loop_period_s = .01
        cfg.update(physical_dt=.01, decimation=2, motion_length=2, tau_limit_enabled=True,
                   tau_limit=[.1]*29)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'wbc.yaml'
            path.write_text(yaml.safe_dump(cfg))
            state = FSMStateWBC_DOU(rd, path)
            state.on_enter()
            with patch.object(state.session, 'run', wraps=state.session.run) as infer:
                for calls in (1, 1, 2, 2, 3):
                    state.run(None)
                    self.assertEqual(infer.call_count, calls)
                    self.assertEqual(state.frame, 1)  # no advance on skipped ticks or beyond truncation
                    self.assertLessEqual(max(abs(rd.q_d_[-31:][state.motor_idx] * state.kp)), .1001)
                final_goal = infer.call_args.args[1]['goal'][0,:290].reshape(5,58)
                np.testing.assert_equal(final_goal[:,:29], np.tile(state.motion.q[1], (5,1)))
            cfg['decimation'] = 1  # now 10 ms rather than model's 20 ms
            path.write_text(yaml.safe_dump(cfg))
            with self.assertRaisesRegex(ValueError, 'control_dt'):
                FSMStateWBC_DOU(rd, path)

    def test_goal_layout(self):
        q = np.arange(145).reshape(5, 29)
        dq = -q - 1
        pelvis = Rotation.from_euler('xyz', [.3, -.2, .7]).as_matrix()
        rot = Rotation.from_euler('x', [.1, .2, .3, .4, .5]).as_matrix()
        goal = encode_goal(q, dq, rot, pelvis)
        self.assertEqual(goal.shape, (1, 320))
        self.assertEqual(goal.dtype, np.float32)
        for i in range(5):
            np.testing.assert_equal(goal[0, i*58:(i+1)*58], np.r_[q[i], dq[i]])
            np.testing.assert_allclose(goal[0, 290+i*6:296+i*6], (pelvis.T @ rot[i])[:, :2].flatten(), atol=1e-7)

    def test_npz_fsm_and_inputs(self):
        cfg = yaml.safe_load((ROOT.parents[1] / 'config/dex_config.yaml').read_text())
        rd, keys = RobotData(), KeyboardController()
        with patch('xmigcs.FSM.robot_fsm.xlog'):
            fsm = RobotFSMImpl(rd, cfg)
            def tick(key, name):
                keys._process_key(key)
                rd.time_now_ += .02
                fsm.run_fsm(keys.get_keyboard_flag())
                self.assertEqual(fsm.current_state.name, name)
            tick('b', 'STOP')
            tick('z', 'STANDZERO')
            rd.q_a_[-31:] = .12
            rd.q_dot_a_[-31:] = -.35
            rd.imu_data_[:6] = [.7, -.2, .3, .1, .2, .3]
            state = next(s for s in fsm.state_objects.values() if isinstance(s, FSMStateWBC_DOU))
            with patch.object(state.session, 'run', wraps=state.session.run) as infer:
                tick('b', 'WBC_DOU')
                X = infer.call_args.args[1]
                pelvis = Rotation.from_euler('xyz', [.3, -.2, .7]).as_matrix()
                expected = np.r_[-pelvis[2], [.1,.2,.3], .12-state.default, np.full(29,-.35), np.zeros(29)]
                np.testing.assert_allclose(X['history'][0,0], expected, atol=1e-6)
                with np.load(ROOT/'motion/walk1_subject1.npz') as data:
                    np.testing.assert_equal(X['goal'][0,:290].reshape(5,58),
                                            np.c_[data['joint_pos'][:5],data['joint_vel'][:5]])
                prev = state.previous.copy()
                np.testing.assert_allclose(rd.q_d_[-31:][state.motor_idx], state.offset + state.scale * prev)
                np.testing.assert_equal(rd.joint_kp_p_[state.motor_idx], state.kp)
                state.frame = len(state.motion.q)-1
                for _ in range(2):
                    tick('b', 'WBC_DOU')
                    X = infer.call_args.args[1]
                    np.testing.assert_equal(X['history'][0,0,-29:], prev)
                    np.testing.assert_equal(X['goal'][0,:290].reshape(5,58)[:,:29], np.tile(state.motion.q[-1], (5,1)))
                    prev = state.previous.copy()
                tick('z','STANDZERO')
                tick('b','WBC_DOU')
                self.assertEqual(state.frame, 1)
                np.testing.assert_equal(infer.call_args.args[1]['history'][0,0,-29:], np.zeros(29))
                tick('c','STOP')
                tick('z','STANDZERO')
                tick('b','WBC_DOU')
                rd.diagnostic_info['motor_status'] = {51: 1}
                tick('b','DAMPING')

    def test_gmr_buffer_and_stall(self):
        cfg = yaml.safe_load((ROOT/'config/wbc_dou.yaml').read_text())
        cfg.update(ref_source='gmr', motion_file='../motion/unused.npz')
        rd = RobotData()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'gmr.yaml'
            path.write_text(yaml.safe_dump(cfg))
            s = FSMStateWBC_DOU(rd, path)
        rd.q_a_[-31:] = .2
        s.on_enter()
        with patch.object(s.session, 'run', wraps=s.session.run) as infer:
            s.run(None)
            infer.assert_not_called()
            np.testing.assert_equal(rd.q_d_[-31:][s.motor_idx], rd.get_joint_pos()[s.motor_idx])
            rd.ref_body_pos_w = rd.ref_body_lin_vel_w = rd.ref_body_ang_vel_w = np.zeros((24,3))
            rd.ref_body_quat_w = np.tile([1.,0.,0.,0.], (24,1))
            rd.ref_joint_vel = np.zeros(29)
            for i in range(6):
                stamp = 10. + .02*i
                rd.ref_sample_time = rd.ref_received_time = stamp
                rd.ref_joint_pos = np.arange(29)*.001 + i*.01
                with patch('time.monotonic', return_value=stamp):
                    s.run(None)
            goal = infer.call_args.args[1]['goal']
            ix = cfg['gmr_joint_names'].index('knee_pitch_l_joint')
            np.testing.assert_allclose(goal[0,:290].reshape(5,58)[:,3], np.arange(1,6)*.01 + ix*.001, atol=1e-6)
            with patch('time.monotonic', return_value=11.):
                s.run(None)
                np.testing.assert_equal(infer.call_args.args[1]['goal'], goal)
                s.on_enter(); infer.reset_mock(); s.run(None); infer.assert_not_called()
