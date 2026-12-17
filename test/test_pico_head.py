"""Offline tests. No robot, ROS graph or motor publishers are started."""
from pathlib import Path
import queue
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
from sensor_msgs.msg import JointState
import yaml

from xmigcs.common.body_id_map import BodyServoIdMap
from xmigcs.common.joystick import ControlFlag
from xmigcs.common.robot_data import RobotData
from xmigcs.common.robot_interface import RobotInterfaceImpl
from xmigcs.policy.supermimic_wbc.head_tracking import HeadTracking
from xmigcs.policy.supermimic_wbc.fsm_supermimic_wbc import FSMStateSUPERMIMIC_WBC


class HeadTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / 'src/xmigcs/policy/supermimic_wbc/config/supermimic_wbc.yaml'
        self.cfg = yaml.safe_load(path.read_text())
        self.cfg.update(ref_source='gmr', recording={'enabled': False})
        self.cfg['head_tracking']['enabled'] = True
        self.rd = rd = RobotData()
        self.io = io = RobotInterfaceImpl.__new__(RobotInterfaceImpl)
        io.robot_data_ = rd
        io.id_map = BodyServoIdMap()
        io.id_map.body_can_id_map_init()
        io.zero_pos = io.zero_offset = np.zeros(31)
        io.motor_dir = np.ones(31)
        io.floating_base_dof = 6
        io.queue_head_motor_state = queue.Queue()
        io.node = Mock()
        io.node.get_clock().now().nanoseconds = 10_000_000_000

    def test_fresh_named_pairs_only(self):
        msg = JointState(name=['head_yaw_joint','head_pitch_joint'], position=[.4, -.2])
        msg.header.stamp.sec = 9
        self.io._head_target_callback(msg)
        self.assertIsNone(self.rd.head_reference)
        msg.header.stamp.sec = 10
        with patch('time.monotonic', return_value=10.):
            self.io._head_target_callback(msg)
        good = self.rd.head_reference
        self.assertEqual(good, (10., 10_000_000_000, -.2, .4))
        msg.position = [.1, .2]
        self.io._head_target_callback(msg)
        msg.header.stamp.nanosec = 1000
        msg.position = [float('nan'), .2]
        self.io._head_target_callback(msg)
        msg.name = ['head_yaw_joint'] * 2
        msg.position = [.1, .2]
        self.io._head_target_callback(msg)
        self.assertIs(self.rd.head_reference, good)

    def test_feedback_and_limits(self):
        head = HeadTracking(self.cfg['head_tracking'], .02)
        rd = self.rd
        rd.head_reference = (10., 1, 1., -2.)
        head.apply(rd, 10., True)
        self.assertFalse(rd.wbc_head_active)
        feedback = NS(status=[NS(name=2, pos=.2), NS(name=1, pos=.1)])
        self.io.queue_head_motor_state.put((10., feedback))
        self.io._read_head_feedback()
        self.io._read_head_feedback()
        self.assertEqual(rd.head_feedback_time, 10.)
        head.apply(rd, 10., True)
        np.testing.assert_allclose(rd.q_d_[-2:], [.11, .186])
        for i in range(1, 80):
            t = 10. + i*.02
            rd.head_reference = (t, i+1, 1., -2.)
            rd.head_feedback_time = t
            head.apply(rd, t, True)
        np.testing.assert_allclose(rd.q_d_[-2:], [.17, -.52])
        rd.head_reference = (t, 99, -.2, .2)
        head.apply(rd, t, False)
        np.testing.assert_allclose(rd.q_d_[-2:], [.17, -.52])
        rd.head_feedback_time = t + .2
        head.apply(rd, t + .2, True)
        np.testing.assert_allclose(rd.q_d_[-2:], [.17, -.52])
        head.apply(rd, t + .4, True)
        self.assertFalse(rd.wbc_head_active)
        feedback.status[0].name = 1
        self.io.queue_head_motor_state.put((12., feedback))
        self.io._read_head_feedback()
        self.assertIsNone(rd.head_feedback_time)

    def test_actor_and_bridge(self):
        rd, io = self.rd, self.io
        state = FSMStateSUPERMIMIC_WBC(rd, config=self.cfg)
        state.on_enter()
        self.addCleanup(state.on_exit)
        io._gmr_num_bodies, io._gmr_num_actions = 24, 29
        io._gmr_prev_time = io._gmr_curr_time = io._gmr_prev_frame = io._gmr_curr_frame = None
        io._gmr_shared_pending_gmr = None
        io._poll_gmr_shared_receiver = Mock()
        io.queue_realtime_gmr_state = queue.Queue()
        io._gmr_interp_delay_sec = .012
        payload = np.zeros(232, np.float32)
        payload[72:168:4] = 1.
        io.queue_realtime_gmr_state.put((10.,payload))
        io.current_state = NS(name='SUPERMIMIC_WBC')
        io.head_control_status = [io.current_state]
        io.legs_control_status = io.waist_control_status = io.arms_control_status = []
        io.pub_leg_motor_cmd = io.pub_head_motor_cmd = Mock()
        self.assertFalse(io._head_output_allowed(io.current_state))
        rd.head_feedback_time = 10.
        rd.head_reference = (10., 1, -.3, .5)
        with patch('time.monotonic', return_value=10.):
            io.get_realtime_gmr_data()
            state.run(ControlFlag())
        self.assertTrue(io._head_output_allowed(io.current_state))
        self.assertEqual(state.policy_steps, 1)
        np.testing.assert_allclose(rd.q_d_[6:35][state.lab2mj], state._last_joint_target)
        np.testing.assert_allclose(rd.q_d_[-2:], [-.01, .014])
        with patch('xmigcs.common.robot_interface.HeadCtrl', lambda: NS(header=NS()), create=True), \
             patch('xmigcs.common.robot_interface.BridgeMotorCtrl', NS, create=True):
            io._publish_motor_commands_ros2_bridge()
        msgs = io.pub_head_motor_cmd.publish.call_args.args[0].ctrl
        self.assertEqual([m.name for m in msgs], [1, 2])
        np.testing.assert_allclose([m.pos for m in msgs], [-.01, .014])
        self.assertTrue(all(m.kp == 20 and m.kd == 1 and m.tor == m.spd == 0 for m in msgs))
        state.on_exit()
        self.assertFalse(io._head_output_allowed(io.current_state))
        state.on_enter()
        self.assertIsNone(rd.head_reference)

    def test_bodyctrl_when_configured(self):
        from xmigcs.common.robot_interface import import_bodyctrl_msgs
        from builtin_interfaces.msg import Time
        if import_bodyctrl_msgs() is None:
            self.skipTest('bodyctrl_msgs not installed')
        io = self.io
        io.current_state = NS(name='SUPERMIMIC_WBC')
        io.head_control_status = [io.current_state]
        io.legs_control_status = io.waist_control_status = io.arms_control_status = []
        io.comm_mode = 'ros2'
        io.pub_head_motor_cmd = Mock()
        io.node.get_clock().now().to_msg.return_value = Time(sec=10)
        io.publish_motor_commands()
        io.pub_head_motor_cmd.publish.assert_not_called()
        self.rd.wbc_head_active = True
        self.rd.q_d_[-2:] = [.1, -.2]
        io.publish_motor_commands()
        cmds = io.pub_head_motor_cmd.publish.call_args.args[0].cmds
        self.assertEqual([m.name for m in cmds], [1, 2])
        np.testing.assert_allclose([m.pos for m in cmds], [.1, -.2])
