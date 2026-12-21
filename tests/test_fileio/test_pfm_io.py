import numpy as np
import pytest

from mmdepth.fileio import bytes_from_pfm, pfm_from_bytes, read_pfm, write_pfm
from mmdepth.fileio.disp_io import disp_from_byte, disp_to_byte


@pytest.mark.parametrize('shape', [(1, 4), (2, 1, 1), (2, 4, 3)])
def test_pfm_bytes(shape):
    image = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    payload = bytes_from_pfm(image, scale=2.0)
    assert isinstance(payload, bytes)
    expected = image[..., 0] if image.ndim == 3 and shape[-1] == 1 else image
    decoded = pfm_from_bytes(bytearray(payload))
    np.testing.assert_array_equal(decoded, expected * 2)


def test_pfm_file(tmp_path):
    image = np.arange(6, dtype=np.float32).reshape(2, 3)
    path = tmp_path / 'image.pfm'
    write_pfm(path, image)
    np.testing.assert_array_equal(read_pfm(str(path)), image)


def test_pfm_disparity():
    image = np.arange(12, dtype=np.float32).reshape(2, 2, 3)
    decoded = disp_from_byte(disp_to_byte(image))
    np.testing.assert_array_equal(decoded, image[..., 0])


def test_big_endian_grayscale():
    # PFM stores the bottom row first. A positive scale denotes big endian.
    payload = b'Pf\n2 2\n0.5\n' + np.array([6, 8, 2, 4], dtype='>f4').tobytes()
    np.testing.assert_array_equal(pfm_from_bytes(payload), [[1, 2], [3, 4]])
