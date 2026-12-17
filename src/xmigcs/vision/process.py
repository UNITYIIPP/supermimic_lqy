"""Keep ROS video, codec libraries and their scheduling out of the WBC process."""
import argparse
from ipaddress import IPv4Address
import logging
import os
from pathlib import Path
import subprocess
import sys

import yaml


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'config' / 'dex_config.yaml'


def start_vision(config, config_file):
    cfg = config.get('pico_vision')
    if config.get('sim') or not isinstance(cfg, dict) or cfg.get('enabled') is not True:
        return None
    try:
        # Import explicitly so this also works with compiled Cython wheels.
        return subprocess.Popen([
            sys.executable, '-c', 'from xmigcs.vision.process import main; main()',
            '--config', str(config_file), '--parent-pid', str(os.getpid()),
        ], start_new_session=True)
    except OSError as exc:
        logging.getLogger(__name__).error('Cannot start PICO video: %s', exc)
        return None


def stop_vision(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main():
    parser = argparse.ArgumentParser(description='Run only PICO camera return, without motor control')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--parent-pid', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    # Reset inherited chrt priority before initializing ROS and encoder workers.
    os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
    with args.config.open(encoding='utf-8') as f:
        cfg = yaml.safe_load(f)['pico_vision']
    if IPv4Address(cfg['bind_ip']).is_unspecified:
        raise ValueError('Use a specific interface IPv4 address for pico_vision.bind_ip')
    if IPv4Address(cfg['pico_ip']).is_unspecified:
        raise ValueError('Set pico_vision.pico_ip to the headset address')
    if cfg.get('ros_domain_id') is not None:
        os.environ['ROS_DOMAIN_ID'] = str(cfg['ros_domain_id'])
    for key in ('control_port', 'width', 'height', 'fps', 'bitrate', 'threads'):
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError(f'pico_vision.{key} must be a positive integer')
    if cfg['height'] % 2:
        raise ValueError('H.264 YUV420 requires even image height')
    if cfg.get('cpus'):
        os.sched_setaffinity(0, cfg['cpus'])
    from .node import run
    run(cfg, args.parent_pid)
