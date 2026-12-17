"""Offline regression: ROS messages may be imported, but no ROS node is created."""
import queue
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import yaml

from xmigcs.common.joystick import ControlFlag
from xmigcs.common.robot_data import RobotData
from xmigcs.common.robot_interface import RobotInterfaceImpl
from xmigcs.common.stdin_keyboard_control import KeyboardController
from xmigcs.FSM.robot_fsm import RobotFSMImpl
from xmigcs.policy.supermimic.fsm_supermimic import FSMStateSUPERMIMIC
from xmigcs.policy.supermimic_wbc.fsm_supermimic_wbc import FSMStateSUPERMIMIC_WBC


ROOT = Path(__file__).resolve().parents[1] / 'src/xmigcs'
CONFIG = yaml.safe_load((ROOT / 'config/dex_config.yaml').read_text())


def wbc_export(sparse5):
    stem = 'model/sparse5/ckpt_320000_sparse5_1213' if sparse5 else 'model/policySuper_party1209'
    return dict(sparse5=sparse5, model_path=stem + '.onnx', policy_config=stem + '.yaml')


class MimicTests(unittest.TestCase):
    def test_keyboard_and_real_registry(self):
        with patch('xmigcs.FSM.robot_fsm.xlog'):
            rd, keys = RobotData(), KeyboardController()
            fsm = RobotFSMImpl(rd, CONFIG)
            states = {enum.name: state for enum, state in fsm.state_objects.items()}
            self.assertEqual(set(states), set(CONFIG['states']))
            for name in ('SUPERMIMIC', 'SUPERMIMIC_WBC'):
                states[name]._record_enabled = False
                self.addCleanup(states[name].on_exit)
                for group in ('arms_control_status', 'waist_control_status'):
                    self.assertIn(name, CONFIG['robot_interface'][group])

            def tick(key, expected):
                rd.time_now_ += .02
                if key:
                    keys._process_key(key)
                fsm.run_fsm(keys.get_keyboard_flag())
                self.assertEqual(fsm.current_state.name, expected)

            keys._process_key('u')
            self.assertEqual(keys.get_keyboard_flag().fsm_state_command, 'gotoTELEOP_YIBO')
            tick('v', 'STOP')
            tick('p', 'STOP')
            tick('z', 'STANDZERO')
            tick('u', 'TELEOP_YIBO')
            tick('c', 'STOP')
            tick('z', 'STANDZERO')
            tick('v', 'SUPERMIMIC')
            tick('p', 'SUPERMIMIC')  # no direct crossing
            sup = states['SUPERMIMIC']
            last = sup.motion_.length - 1
            sup._frame = last - 1
            with patch.object(sup.motion_, 'frame', wraps=sup.motion_.frame) as frame, \
                 patch.object(sup, 'compute_actions', wraps=sup.compute_actions) as infer:
                tick('v', 'SUPERMIMIC')
                for _ in range(3):
                    tick(None, 'SUPERMIMIC')
                    self.assertEqual(sup._frame, last)
                self.assertEqual([c.args[0] for c in frame.call_args_list], [last - 1, last, last, last])
                self.assertEqual(infer.call_count, 4)
            tick('c', 'STOP')
            tick('z', 'STANDZERO')
            tick('p', 'SUPERMIMIC_WBC')
            tick('v', 'SUPERMIMIC_WBC')
            party = states['SUPERMIMIC_WBC']
            party._frame = party.motion_.length - 1
            tick('p', 'SUPERMIMIC_WBC')
            last_steps = party.policy_steps
            tick(None, 'SUPERMIMIC_WBC')
            self.assertEqual((party._frame, party.policy_steps), (party.motion_.length - 1, last_steps + 1))
            tick('z', 'STANDZERO')
            tick('p', 'SUPERMIMIC_WBC')
            self.assertEqual(party.policy_steps, 1)
            tick('c', 'STOP')
            tick('z', 'STANDZERO')
            tick('v', 'SUPERMIMIC')
            self.assertEqual(sup._frame, sup._start_frame + 1)
            sup._frame = last
            rd.diagnostic_info['motor_status'] = {51: 1}
            tick(None, 'DAMPING')  # hardware protection still wins during the hold

    def test_npz_recording_reentry_and_motor_gains(self):
        for cls in (FSMStateSUPERMIMIC, FSMStateSUPERMIMIC_WBC):
            with self.subTest(policy=cls.__name__), tempfile.TemporaryDirectory() as tmp:
                rd = RobotData()
                s = cls(rd)
                s._record_dir = Path(tmp)
                for count in (3, 1):
                    s.on_enter()
                    try:
                        for _ in range(count):
                            s.run(ControlFlag())
                    finally:
                        s.on_exit()
                    path, = Path(tmp).glob('*.csv')
                    with path.open() as f:
                        rows = list(csv.DictReader(f))
                    self.assertEqual([int(row['reference_frame']) for row in rows], list(range(count)))
                    np.testing.assert_array_equal(rd.joint_kp_p_[s.lab2mj], s.stiffness_array_seq)
                    np.testing.assert_array_equal(rd.joint_kd_p_[s.lab2mj], s.damping_array_seq)
                    np.testing.assert_array_equal(rd.q_d_[-31:][s.lab2mj], s._last_joint_target)
                    np.testing.assert_array_equal(rd.joint_kp_p_[-2:], [0., 0.])

    def test_wbc_npz_interface_switch(self):
        cfg = yaml.safe_load((ROOT / 'policy/supermimic_wbc/config/supermimic_wbc.yaml').read_text())
        cfg.update(ref_source='npz', recording={'enabled': False})
        for sparse in (False, True):
            with self.subTest(sparse=sparse):
                state = FSMStateSUPERMIMIC_WBC(RobotData(), config=dict(cfg, **wbc_export(sparse)))
                state.on_enter()
                state._frame = state.motion_.length - 1
                state.run(ControlFlag())
                self.assertTrue(np.isfinite(state.actions_).all())
                self.assertEqual(state._frame, state.motion_.length - 1)
                if sparse:
                    poses = state.onnx_inputs_['ref_kp'].reshape(11, 6, 7)
                    np.testing.assert_array_equal(poses, np.repeat(poses[:1], 11, axis=0))
                    np.testing.assert_allclose(poses[0, 0, :3], state.motion_.root_p[-1], atol=1e-6)
                    np.testing.assert_allclose(np.linalg.norm(poses[:, :, 3:], axis=2), 1., atol=1e-6)
                else:
                    q, root = state.motion_.window(state._frame)
                    np.testing.assert_array_equal(state.onnx_inputs_['ref_joint_pos'], q)
                    np.testing.assert_array_equal(state.onnx_inputs_['ref_root'], root)
                state.on_exit()
        with self.assertRaisesRegex(ValueError, 'YAML boolean'):
            FSMStateSUPERMIMIC_WBC(RobotData(), config=dict(cfg, sparse5='Ture'))

    def test_wbc_rejects_mismatched_exports(self):
        cfg = yaml.safe_load((ROOT / 'policy/supermimic_wbc/config/supermimic_wbc.yaml').read_text())
        for mode in (True, False):
            for field in ('model_path', 'policy_config'):
                with self.subTest(mode=mode, field=field):
                    selected = dict(cfg, **wbc_export(mode))
                    selected[field] = wbc_export(not mode)[field]
                    with self.assertRaisesRegex(ValueError, f'sparse5={mode}: incompatible {field}'):
                        FSMStateSUPERMIMIC_WBC(RobotData(), config=selected)

    def test_live_sources_and_interpolated_timestamps(self):
        for name, cls, sparse5 in [('supermimic_wbc', FSMStateSUPERMIMIC_WBC, True),
                                   ('supermimic_wbc', FSMStateSUPERMIMIC_WBC, False),
                                   ('supermimic', FSMStateSUPERMIMIC, False)]:
            with self.subTest(name=name, sparse5=sparse5), tempfile.TemporaryDirectory() as tmp:
                cfg = yaml.safe_load((ROOT / f'policy/{name}/config/{name}.yaml').read_text())
                if name == 'supermimic_wbc':
                    cfg.update(wbc_export(sparse5))
                cfg.update(ref_source='gmr', motion_path='unused.npz', recording={'enabled': False})
                path = Path(tmp) / 'config.yaml'
                path.write_text(yaml.safe_dump(cfg))
                rd = RobotData()
                rd.q_a_[6:] = np.linspace(.01, .3, 31)
                state = cls(rd, config_path=str(path))
                self.addCleanup(state.on_exit)
                state.on_enter()
                # Real decode/interpolate/publish path; replace only the ROS/IPC transport.
                io = RobotInterfaceImpl.__new__(RobotInterfaceImpl)
                io.robot_data_, io._gmr_num_bodies, io._gmr_num_actions = rd, 24, 29
                io._gmr_prev_time = io._gmr_curr_time = None
                io._gmr_prev_frame = io._gmr_curr_frame = io._gmr_shared_pending_gmr = None
                io._gmr_interp_delay_sec = .01
                io.queue_realtime_gmr_state = queue.Queue()
                io._poll_gmr_shared_receiver = Mock()

                def step(now, stamp=None, marker=.1):
                    if stamp is not None:
                        payload = np.zeros(232, np.float32)
                        payload[72:168:4] = 1  # wxyz, all bodies
                        payload[168:197] = marker + np.arange(29) / 100
                        io.queue_realtime_gmr_state.put_nowait((stamp, payload))
                    with patch('time.monotonic', return_value=now):
                        io.get_realtime_gmr_data()
                        state.run(ControlFlag())

                step(10.)
                self.assertTrue(state.is_first_obs_)
                np.testing.assert_array_equal(state._last_joint_target, rd.get_joint_pos()[state.lab2mj])
                step(10.02, 10.02)
                self.assertFalse(state.is_first_obs_)
                step(10.04, 10.04, .15)
                self.assertAlmostEqual(rd.ref_sample_time, 10.03)
                self.assertEqual(rd.ref_received_time, 10.04)
                step(10.06)  # clamp to last packet; duplicate polls must not renew its timestamp
                step(10.08)
                self.assertAlmostEqual(rd.ref_sample_time, 10.04)
                perm = [cfg['gmr_joint_names'].index(n) for n in state.joint_seq]
                if name == 'supermimic_wbc':
                    # This packet is newer than the last 20 ms resampling tick.
                    step(10.10, 10.085, .22)
                    expected = .22 + np.arange(29)[perm] / 100
                    self.assertFalse(np.allclose(state._gmr.current['q'], expected))
                    with patch.object(state.ort_session_, 'run', wraps=state.ort_session_.run) as infer:
                        # The first packet on reconnect still blends across the gap.
                        ticks = [(10.24,), (10.26,), (10.28, 10.28, .4)]
                        for count, args in enumerate(ticks, 1):
                            rd.q_a_[6:] += .01
                            step(*args)
                            self.assertEqual(infer.call_count, count)
                            self.assertAlmostEqual(state._gmr.current_time, 10.085)
                            self.assertFalse(state._gmr.has_next)
                            np.testing.assert_allclose(state._reference_joints.reshape(-1, 29),
                                                       np.tile(expected, (state.reference_frames, 1)), atol=1e-6)
                            np.testing.assert_allclose(state.proprio_hist_[-1, :29],
                                                       rd.get_joint_pos()[state.lab2mj] - state.default_angles_lab,
                                                       atol=1e-6)
                else:
                    step(10.26)
                    self.assertEqual(rd.ref_received_time, 10.04)
                    np.testing.assert_allclose(state.goal_history_[0, -1, :29], state._gmr.latest['q'])
                    step(10.28, 10.28, .4)  # interpolated across gap: discard
                step(10.30, 10.30, .4)  # first fresh sample after gap
                expected = .4 + np.arange(29)[perm] / 100
                if sparse5:
                    kp = state.onnx_inputs_['ref_kp'].reshape(11, 6, 7)
                    expected_pose = state.keypoints.poses(expected, np.array([0, 0, 0, 1, 0, 0, 0]))
                    np.testing.assert_allclose(kp, np.tile(expected_pose.reshape(1, 6, 7), (11, 1, 1)), atol=1e-6)
                elif name == 'supermimic_wbc':
                    np.testing.assert_allclose(state.onnx_inputs_['ref_joint_pos'].reshape(12, 29),
                                               np.tile(expected, (12, 1)), atol=1e-6)
                else:
                    np.testing.assert_allclose(state.goal_history_[0, -1, :29], expected, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
