"""XRoboToolkit v1 TCP control framing and ZED camera requests."""
from dataclasses import dataclass
import struct


MAX_BODY = 4096
LENGTH = struct.Struct('!I')
INT = struct.Struct('<i')
CAMERA_FIELDS = struct.Struct('<7i')


@dataclass(frozen=True)
class OpenCamera:
    port: int
    fps: int
    bitrate: int


def _string(data, offset):
    if offset >= len(data):
        raise ValueError('Missing camera string')
    end = offset + 1 + data[offset]
    if end > len(data):
        raise ValueError('Truncated camera string')
    return data[offset + 1:end].decode('ascii'), end


def _parse(body, peer, width, height):
    size = INT.unpack_from(body)[0]
    if not 0 < size <= len(body) - 8:
        raise ValueError('Invalid command length')
    command = body[4:4 + size].rstrip(b'\0')
    data = body[8 + size:]
    if INT.unpack_from(body, 4 + size)[0] != len(data):
        raise ValueError('Invalid data length')
    if command == b'CLOSE_CAMERA':
        return None
    if command != b'OPEN_CAMERA' or data[:3] != b'\xca\xfe\x01' or len(data) < 31:
        raise ValueError('Expected XRoboToolkit OPEN_CAMERA v1')
    w, h, fps, bitrate, hevc, _, port = CAMERA_FIELDS.unpack_from(data, 3)
    camera, offset = _string(data, 31)
    ip, end = _string(data, offset)
    if end != len(data) or ip != peer or not 1024 <= port <= 65535:
        raise ValueError('Video destination must be the control peer on an unprivileged port')
    if camera != 'ZED' or hevc or (w, h) != (2 * width, height):
        raise ValueError(f'Select ZEDMINI H.264 at {2 * width}x{height}')
    if fps <= 0 or bitrate <= 0:
        raise ValueError('Invalid frame rate or bitrate')
    return OpenCamera(port, fps, bitrate)


def receive_commands(buffer, chunk, peer, width, height):
    """Keep incomplete TCP frames in buffer. None is CLOSE_CAMERA."""
    buffer.extend(chunk)
    commands = []
    while len(buffer) >= LENGTH.size:
        size = LENGTH.unpack_from(buffer)[0]
        if not 8 <= size <= MAX_BODY:
            raise ValueError('Invalid control frame size')
        end = LENGTH.size + size
        if len(buffer) < end:
            break
        commands.append(_parse(bytes(buffer[LENGTH.size:end]), peer, width, height))
        del buffer[:end]
    return commands
