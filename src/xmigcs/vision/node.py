"""One PICO control client and one reverse video connection per session."""
from contextlib import ExitStack
import logging
import os
import select
import socket
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

from .encoder import StereoEncoder
from .protocol import LENGTH, receive_commands

# rclpy's per-call-site severity tracking cannot distinguish compiled Cython lines.
log = logging.getLogger('xmigcs_pico_vision')


class VisionNode(Node):
    def __init__(self, cfg, parent_pid):
        super().__init__('xmigcs_pico_vision')
        self.cfg = cfg
        self.parent_pid = parent_pid
        self.latest = None

    def running(self):
        return rclpy.ok() and (self.parent_pid is None or os.getppid() == self.parent_pid)

    def serve(self):
        address = (self.cfg['bind_ip'], self.cfg['control_port'])
        with socket.create_server(address, backlog=1) as server:
            server.settimeout(0.2)
            log.info('PICO listening on %s, waiting for OPEN_CAMERA', address)
            while self.running():
                try:
                    control, (peer, _) = server.accept()
                except socket.timeout:
                    continue
                with control:
                    if peer != self.cfg['pico_ip']:
                        log.warning('Rejected PICO client %s', peer)
                        continue
                    try:
                        self._session(control, peer)
                    except (OSError, ValueError, RuntimeError) as exc:
                        if self.running():
                            log.warning('PICO %s disconnected: %s', peer, exc)
                    finally:
                        self.latest = None

    def _image(self, msg):
        self.latest = msg

    def _connect(self, control, peer, port):
        # The headset may start its decoder listener just after sending OPEN.
        deadline = time.monotonic() + 5
        while self.running():
            try:
                return socket.create_connection((peer, port), timeout=0.25)
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                if select.select([control], [], [], 0.1)[0]:
                    return None  # CLOSE, replacement OPEN, or control disconnect
        return None

    def _session(self, control, peer):
        cfg = self.cfg
        control.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        control.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 5)
        control.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 2)
        control.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3)
        buffer = bytearray()
        video = encoder = None
        idle_until = time.monotonic() + 15
        with ExitStack() as stream:
            while self.running():
                readers = [control] if video is None else [control, video]
                ready = select.select(readers, [], [], 0.1 if video is None else 0)[0]
                if control in ready:
                    data = control.recv(4096)
                    if not data:
                        return
                    commands = receive_commands(buffer, data, peer, cfg['width'], cfg['height'])
                    if commands:
                        # When commands coalesce, only the final camera state matters.
                        request = commands.pop()
                        stream.close()
                        self.latest = video = encoder = None
                        idle_until = time.monotonic() + 15
                        if request is None:
                            log.info('PICO camera closed')
                            continue
                        video = self._connect(control, peer, request.port)
                        if video is None:
                            continue
                        stream.enter_context(video)
                        video.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        video.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 128 * 1024)
                        encoder = StereoEncoder(cfg, request)
                        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
                        sub = self.create_subscription(Image, cfg['topic'], self._image, qos)
                        stream.callback(self.destroy_subscription, sub)
                        next_frame = time.monotonic()
                        last_image = next_frame
                        log.info(
                            f"Streaming {cfg['topic']} to {peer}:{request.port}, "
                            f'H.264 up to {encoder.fps} fps (requested {request.fps})')
                        continue
                if video is None:
                    if time.monotonic() >= idle_until:
                        return
                    continue
                if video in ready:
                    return  # the reverse channel is send-only
                # Only this process waits for ROS, encodes and sends. Keep at most
                # the latest frame while pacing a faster camera to the FPS cap.
                delay = next_frame - time.monotonic()
                wait = min(0.02, max(0, delay)) if self.latest is not None else 0.02
                rclpy.spin_once(self, timeout_sec=wait)
                now = time.monotonic()
                if now - last_image > 5:
                    raise TimeoutError(f"No image on {cfg['topic']} for 5 s")
                if self.latest is None or now < next_frame:
                    continue
                image, self.latest = self.latest, None
                last_image = now
                next_frame = max(next_frame + 1 / encoder.fps, now + 0.5 / encoder.fps)
                for packet in encoder.encode(image):
                    video.sendall(LENGTH.pack(packet.size) + bytes(packet))


def run(cfg, parent_pid):
    logging.basicConfig(level=logging.INFO, format='[%(levelname)s] [%(name)s] %(message)s')
    rclpy.init(args=[])
    node = VisionNode(cfg, parent_pid)
    try:
        node.serve()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
