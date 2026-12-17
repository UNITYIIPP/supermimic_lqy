"""Run on loopback in an isolated ROS domain. No robot control imports."""
import os
import select
from pathlib import Path
import socket
import struct
import tempfile
import time
import unittest

import av
import numpy as np
import yaml

from xmigcs.vision.encoder import StereoEncoder
from xmigcs.vision.process import DEFAULT_CONFIG, start_vision, stop_vision
from xmigcs.vision.protocol import OpenCamera, receive_commands


HOST = '127.0.0.1'


def command(name, data=b''):
    body = struct.pack('<i', len(name)) + name + struct.pack('<i', len(data)) + data
    return struct.pack('!I', len(body)) + body


def open_camera(port=15001, ip=HOST, hevc=0, width=2560):
    fields = struct.pack('<7i', width, 720, 60, 4000000, hevc, 0, port)
    return command(b'OPEN_CAMERA\0', b'\xca\xfe\x01' + fields + b'\x03ZED' + bytes([len(ip)]) + ip.encode())


CLOSE = command(b'CLOSE_CAMERA')


class ProtocolTest(unittest.TestCase):
    def test_fragmentation_and_coalescing(self):
        buffer = bytearray()
        message = open_camera()
        for byte in message[:10]:
            self.assertEqual(receive_commands(buffer, bytes([byte]), HOST, 1280, 720), [])
        self.assertEqual(receive_commands(buffer, message[10:] + CLOSE, HOST, 1280, 720),
                         [OpenCamera(15001, 60, 4000000), None])
        self.assertFalse(buffer)

    def test_reject_invalid_requests(self):
        for data in (open_camera(ip='127.0.0.2'), open_camera(port=80), open_camera(port=65536),
                     open_camera(hevc=1), open_camera(width=1280), command(b'OPEN_CAMERA', b'\xca\xfe\x01'),
                     command(b'OPEN_CAMERA', bytes(40)), command(b'bad'), struct.pack('!I', 4097),
                     struct.pack('!Iii', 8, -1, 0), CLOSE[:20] + b'\xff\xff\xff\xff'):
            with self.subTest(data=data), self.assertRaises(ValueError):
                receive_commands(bytearray(), data, HOST, 1280, 720)

    def test_autostart_opt_in(self):
        self.assertIsNone(start_vision({}, DEFAULT_CONFIG))
        self.assertIsNone(start_vision({'sim': True, 'pico_vision': {'enabled': True}}, DEFAULT_CONFIG))
        self.assertIsNone(start_vision({'pico_vision': {'enabled': False}}, DEFAULT_CONFIG))

    def test_stride_bgr_and_invalid_image(self):
        from sensor_msgs.msg import Image
        cfg = dict(width=64, height=32, fps=30, bitrate=4000000, threads=2)
        encoder = StereoEncoder(cfg, OpenCamera(15001, 60, 4000000))
        self.assertEqual(encoder.fps, 30)
        msg = Image(width=64, height=32, encoding='bgr8', step=196)
        with self.assertRaises(ValueError):
            encoder.encode(msg)
        msg.data = (b'\x00\x00\xff' * 64 + bytes(4)) * 32
        packets = encoder.encode(msg)
        frame = av.CodecContext.create('h264', 'r').decode(packets[0])[0]
        self.assertGreater(frame.to_ndarray(format='rgb24')[:, :, 0].mean(), 245)


def read_exact(sock, size):
    data = bytearray()
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise EOFError('video socket closed')
        data.extend(chunk)
    return bytes(data)


@unittest.skipUnless(os.environ.get('ROS_LOCALHOST_ONLY') == '1', 'requires ROS_LOCALHOST_ONLY=1')
class VideoIntegrationTest(unittest.TestCase):
    def wait_count(self, count):
        for _ in range(150):
            if self.publisher.get_subscription_count() == count:
                return
            time.sleep(0.02)
        self.fail(f'expected {count} image subscribers')

    def test_ros_open_decode_close_reconnect(self):
        import rclpy
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image
        rclpy.init(args=[])
        self.addCleanup(rclpy.try_shutdown)
        node = rclpy.create_node('pico_test_camera')
        self.addCleanup(node.destroy_node)
        with socket.create_server((HOST, 0)) as probe:
            addr = probe.getsockname()
        topic = f'/test_camera_{os.getpid()}/image_raw'
        self.publisher = node.create_publisher(Image, topic, qos_profile_sensor_data)
        cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())['pico_vision']
        cfg.update(bind_ip=HOST, pico_ip=HOST, control_port=addr[1], topic=topic, enabled=True,
                   ros_domain_id=None)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'config.yaml'
            config = {'pico_vision': cfg}
            path.write_text(yaml.safe_dump(config))
            proc = start_vision(config, path)
            self.addCleanup(stop_vision, proc)
            for _ in range(100):
                self.assertIsNone(proc.poll())
                try:
                    bad = socket.create_connection(addr, timeout=2)
                    break
                except ConnectionRefusedError:
                    time.sleep(0.05)
            else:
                self.fail('PICO server failed to start')
            with bad:
                bad.sendall(open_camera(ip='127.0.0.2'))
                self.assertEqual(bad.recv(1), b'')
            self.wait_count(0)
            msg = Image(width=1280, height=720, encoding='rgb8', step=3840)
            msg.data = (b'\xff\x00\x00' * 640 + b'\x00\x00\xff' * 640) * 720
            with socket.create_server((HOST, 0)) as listener:
                listener.settimeout(4)
                request = open_camera(port=listener.getsockname()[1])
                # Losing the camera must release the ROS reader and allow a new viewer.
                with socket.create_connection(addr, timeout=2) as control:
                    control.sendall(request)
                    video, _ = listener.accept()
                    with video:
                        video.settimeout(7)
                        self.wait_count(1)
                        self.assertEqual(video.recv(1), b'')
                        self.wait_count(0)
                for action in ('close', 'disconnect', 'shutdown'):
                    with socket.create_connection(addr, timeout=2) as control:
                        control.sendall(request[:5])
                        control.sendall(request[5:])
                        video, _ = listener.accept()
                        with video:
                            video.settimeout(3)
                            self.wait_count(1)
                            decoder = av.CodecContext.create('h264', 'r')
                            for _ in range(3):
                                # A BEST_EFFORT camera can lose the first sample during discovery.
                                for attempt in range(40):
                                    self.publisher.publish(msg)
                                    if select.select([video], [], [], 0.08)[0]:
                                        break
                                else:
                                    self.fail('No frame after repeated publication')
                                size = struct.unpack('!I', read_exact(video, 4))[0]
                                self.assertLess(size, 4 * 1024 * 1024)
                                data = read_exact(video, size)
                                self.assertTrue(data.startswith((b'\x00\x00\x01', b'\x00\x00\x00\x01')))
                                frame = decoder.decode(av.Packet(data))[0].to_ndarray(format='rgb24')
                                self.assertEqual(frame.shape, (720, 2560, 3))
                                for x in (0, 1280):
                                    self.assertGreater(frame[360, x + 100, 0], 245)
                                    self.assertGreater(frame[360, x + 900, 2], 245)
                            if action == 'close':
                                control.sendall(CLOSE)
                            elif action == 'disconnect':
                                control.close()
                            else:
                                stop_vision(proc)
                                self.assertEqual(proc.returncode, 0)
                            self.assertEqual(video.recv(1), b'')
                            self.wait_count(0)
