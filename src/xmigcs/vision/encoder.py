"""Low-latency H.264 side-by-side stream from a single ROS color image."""
from fractions import Fraction

import av
import numpy as np


class StereoEncoder:
    def __init__(self, cfg, request):
        self.width, self.height = cfg['width'], cfg['height']
        self.fps = min(cfg['fps'], request.fps)
        codec = av.CodecContext.create('libx264', 'w')
        codec.width, codec.height = self.width * 2, self.height
        codec.pix_fmt = 'yuv420p'
        codec.time_base = Fraction(1, self.fps)
        codec.framerate = Fraction(self.fps, 1)
        codec.bit_rate = min(cfg['bitrate'], request.bitrate)
        codec.thread_count = cfg['threads']
        codec.options = {
            'preset': 'ultrafast', 'tune': 'zerolatency',
            'x264-params': f'repeat-headers=1:annexb=1:keyint={self.fps}:bframes=0',
        }
        codec.open()
        self.codec = codec
        self.pts = 0
        self.pixels = np.empty((self.height, 2 * self.width, 3), dtype=np.uint8)

    def encode(self, msg):
        fmt = {'rgb8': 'rgb24', 'bgr8': 'bgr24'}.get(msg.encoding)
        if not fmt or (msg.width, msg.height) != (self.width, self.height):
            raise ValueError(f'Expected {self.width}x{self.height} rgb8/bgr8, got '
                             f'{msg.width}x{msg.height} {msg.encoding}')
        if msg.step < 3 * self.width or len(msg.data) != msg.step * msg.height:
            raise ValueError('Invalid ROS image stride or data size')
        # Drivers may pad scanlines. Broadcast one image into both eye views.
        view = np.ndarray((self.height, self.width, 3), dtype=np.uint8,
                          buffer=msg.data, strides=(msg.step, 3, 1))
        self.pixels[:, :self.width] = view
        self.pixels[:, self.width:] = view
        frame = av.VideoFrame.from_ndarray(self.pixels, format=fmt).reformat(format='yuv420p')
        frame.pts = self.pts
        self.pts += 1
        return self.codec.encode(frame)
