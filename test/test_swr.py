"""Offline coverage for the 50 Hz SWR export and its normal FSM entry points."""
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from xmigcs.common.mimic_runtime import MJ_JOINTS_31
from xmigcs.common.robot_data import RobotData
from xmigcs.common.stdin_keyboard_control import KeyboardController, KeyboardFlag
from xmigcs.FSM.robot_fsm import RobotFSMImpl
from xmigcs.policy.swr.fsm_swr import FSMStateSWR


class SWRTests(unittest.TestCase):
    def test_export_history_and_motor_targets(self):
        rd, flag = RobotData(), KeyboardFlag()
        rd.control_loop_period_s = .02
        state = FSMStateSWR(rd)
        meta = state.session.get_modelmeta().custom_metadata_map
        idx = [MJ_JOINTS_31.index(n) for n in meta['joint_names'].split(',')]
        default, scale, kp, kd = (np.fromstring(meta[key], sep=',') for key in
                                  ('default_joint_pos', 'action_scale', 'joint_stiffness', 'joint_damping'))
        distal = [19, 20, 21, 26, 27, 28]
        rd.q_d_[:] = rd.q_dot_d_[:] = rd.tau_d_[:] = -3
        rd.imu_data_[:3] = [0, 0, np.pi/2]
        state.on_enter()
        history = []
        previous = np.zeros(23)
        cases = [(0, 0, 0, 4), (.3, 0, 0, 0), (-.4, .3, 0, 1), (0, .5, 0, 2),
                 (0, 0, .4, 3), (1.19, 0, 0, 0), (1.21, 0, 0, 5)]
        for tick, (vx, vy, yaw, gait) in enumerate(cases * 2):
            flag.x_speed_command, flag.y_speed_command, flag.yaw_speed_command = vx, vy, yaw
            rd.q_a_[6:] = np.arange(31) * .01 + tick * .003
            rd.q_dot_a_[6:] = np.arange(31) * .02 - tick * .003
            rd.imu_data_[3:6] = [tick, .2, -110]
            frame = np.clip(np.r_[rd.imu_data_[3:6], [0, -1, 0], [vx, vy, yaw], np.eye(6)[gait],
                                  rd.q_a_[6:][idx] - default, rd.q_dot_a_[6:][idx], previous, 1], -100, 100)
            history = (history + [frame])[-10:] if history else [frame] * 10
            state.run(flag)
            np.testing.assert_allclose(state.history, history, atol=1e-5, rtol=0)
            expected, = state.session.run(['actions'], {'obs': state.history.copy().reshape(1, 850)})
            previous = np.clip(expected[0], -100, 100)
            np.testing.assert_allclose(state.last_action, previous, atol=1e-5, rtol=0)
            np.testing.assert_allclose(rd.q_d_[6:][idx], default + previous * scale, atol=1e-5)
        for actual, policy, hold in ((rd.joint_kp_p_, kp, 20.), (rd.joint_kd_p_, kd, 1.4)):
            np.testing.assert_allclose(actual[idx], policy)
            np.testing.assert_allclose(actual[distal], hold)
            np.testing.assert_array_equal(actual[29:], 0.)
        np.testing.assert_array_equal(rd.q_d_[6:][distal], 0.)
        np.testing.assert_allclose(rd.q_d_[35:], rd.q_a_[35:])
        for values in (rd.q_dot_d_, rd.tau_d_):
            np.testing.assert_array_equal(values[6:], 0.)
        for values in (rd.q_d_, rd.q_dot_d_, rd.tau_d_):
            np.testing.assert_array_equal(values[:6], -3.)
        state.on_exit()
        state.on_enter()
        state.run(flag)
        np.testing.assert_array_equal(state.history, np.tile(state.history[0], (10, 1)))
        np.testing.assert_array_equal(state.history[:, 61:84], 0.)

    def test_period_mismatch(self):
        rd = RobotData()
        rd.control_loop_period_s = .01
        with self.assertRaisesRegex(ValueError, '20 ms'):
            FSMStateSWR(rd)

    @patch('xmigcs.FSM.robot_fsm.xlog')
    def test_keyboard_transitions(self, _logger):
        config = yaml.safe_load((Path(__file__).resolve().parents[1] / 'src/xmigcs/config/dex_config.yaml').read_text())
        rd, keys = RobotData(), KeyboardController()
        rd.control_loop_period_s = config['control_loop']['wall_clock_period_s'] or config['dt']
        fsm = RobotFSMImpl(rd, config)
        for key, expected in [('m', 'STOP'), ('z', 'STANDZERO'), ('m', 'SWR'),
                              ('c', 'STOP'), ('z', 'STANDZERO'), ('gotoSTART', 'SWR'), ('c', 'STOP')]:
            if len(key) == 1:
                keys._process_key(key)
                flag = keys.get_keyboard_flag()
            else:
                flag = keys.get_keyboard_flag()
                flag.fsm_state_command = key
            rd.time_now_ += rd.control_loop_period_s
            fsm.run_fsm(flag)
            self.assertEqual(fsm.current_state.name, expected)
