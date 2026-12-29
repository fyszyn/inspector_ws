"""Shared ROS 2 Image decoding and RGB8 encoding utilities."""

import numpy as np
from sensor_msgs.msg import Image

_FORMATS = {
    'rgb8': (np.uint8, 3),
    'bgr8': (np.uint8, 3),
    'rgba8': (np.uint8, 4),
    'bgra8': (np.uint8, 4),
    'mono8': (np.uint8, 1),
    '8uc1': (np.uint8, 1),
    'mono16': (np.uint16, 1),
    '16uc1': (np.uint16, 1),
    '32fc1': (np.float32, 1),
}


def decode_image(message: Image) -> np.ndarray:
    """Decode a sensor_msgs/Image into a contiguous numpy array."""
    encoding = message.encoding.lower()
    if encoding not in _FORMATS:
        raise KeyError(f'Unsupported image encoding {message.encoding!r}')
    dtype, channels = _FORMATS[encoding]
    dtype_obj = np.dtype(dtype)
    if getattr(message, 'is_bigendian', 0):
        dtype_obj = dtype_obj.newbyteorder('>')
    bytes_per_pixel = dtype_obj.itemsize * channels
    row_size = message.width * bytes_per_pixel
    if message.step < row_size or len(message.data) < message.step * message.height:
        raise ValueError('Image buffer is shorter than declared dimensions')
    rows = np.frombuffer(message.data, dtype=np.uint8).reshape(
        message.height, message.step
    )[:, :row_size]
    arr = rows.copy().view(dtype_obj).reshape(
        message.height, message.width, channels
    )
    if channels == 1:
        return np.ascontiguousarray(arr[:, :, 0])
    return np.ascontiguousarray(arr)


def encode_rgb8(rgb_image: np.ndarray, header) -> Image:
    """Encode an HxWx3 uint8 RGB numpy array into a sensor_msgs/Image."""
    img = np.ascontiguousarray(rgb_image, dtype=np.uint8)
    height, width, _ = img.shape
    msg = Image()
    msg.header = header
    msg.height = int(height)
    msg.width = int(width)
    msg.encoding = 'rgb8'
    msg.is_bigendian = 0
    msg.step = int(width * 3)
    msg.data = img.tobytes()
    return msg
