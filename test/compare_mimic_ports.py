"""Compare actual ONNX feeds and serial motor commands against an independent checkout.

Source ROS, then: .venv/bin/python test/compare_mimic_ports.py /path/to/xmigcs-hust
Runs both implementations in separate, hardware-free Python processes.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def trace(output):
    from xmigcs.common.joystick import ControlFlag
    from xmigcs.common.robot_data import RobotData
    from xmigcs.policy.supermimic.fsm_supermimic import FSMStateSUPERMIMIC
    from xmigcs.policy.supermimic_wbc.fsm_supermimic_wbc import FSMStateSUPERMIMIC_WBC

    arrays = {}
    for cls in (FSMStateSUPERMIMIC, FSMStateSUPERMIMIC_WBC):
        rd = RobotData()
        s = cls(rd)
        s._record_enabled = False
        real_session = s.ort_session_
        feeds = {}

        class Capture:
            def run(self, names, inputs):
                feeds.clear()
                feeds.update({k: v.copy() for k, v in inputs.items()})
                return real_session.run(names, inputs)

        s.ort_session_ = Capture()
        for start, count in ((0, 16), (s.motion_.length - 3, 3), (0, 2)):
            s._start_frame = start
            s.on_enter()
            for i in range(count):
                t = (start + i) * .02
                rd.time_now_ = t
                rd.q_a_[6:] = .2 * np.sin(np.arange(31) / 5 + t)
                rd.q_dot_a_[6:] = .2 * np.cos(np.arange(31) / 5 + t)
                rd.imu_data_[:6] = np.sin(np.arange(6) + t) * .15
                flag = ControlFlag()
                s.run(flag)
                values = dict(feeds, raw=s.actions_, target=rd.q_d_, velocity=rd.q_dot_d_,
                              torque=rd.tau_d_, kp=rd.joint_kp_p_, kd=rd.joint_kd_p_)
                for k, v in values.items():
                    arrays.setdefault(f'{cls.__name__}/{k}', []).append(v.copy())
                # Source FSM has 2/4 ticks per inference. Held ticks must not infer again.
                for _ in range(s.decimation_ - 1):
                    held = rd.q_d_.copy()
                    s.run(flag)
                    np.testing.assert_array_equal(rd.q_d_, held)
            s.on_exit()
    np.savez(output, **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('upstream', type=Path, nargs='?')
    parser.add_argument('--trace', type=Path)
    args = parser.parse_args()
    if args.trace:
        trace(args.trace)
        return
    if args.upstream is None:
        parser.error('supply the source checkout')
    here = Path(__file__).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        for root, label in [(args.upstream.resolve(), 'source'), (here.parents[1], 'port')]:
            src = root / 'src'
            if not (src / 'xmigcs/policy/supermimic/fsm_supermimic.py').is_file():
                raise ValueError(f'Missing source strategy under {src}')
            env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(src), os.getenv('PYTHONPATH', '')]))
            subprocess.run([sys.executable, '-B', str(here), '--trace', str(Path(tmp) / f'{label}.npz')],
                           env=env, cwd=tmp, check=True)
        with np.load(Path(tmp) / 'source.npz') as a, np.load(Path(tmp) / 'port.npz') as b:
            assert set(a.files) == set(b.files)
            for key in a.files:
                np.testing.assert_allclose(a[key], b[key], rtol=1e-5, atol=1e-6, err_msg=key)
            print('Source vs port: 21 inference frames per policy,', len(a.files),
                  'input/output arrays; max absolute difference:',
                  max(float(np.max(np.abs(a[k] - b[k]))) for k in a.files))


if __name__ == '__main__':
    main()
