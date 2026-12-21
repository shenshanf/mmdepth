# Copyright (c) MMDepth Contributors. All rights reserved.
from pathlib import Path
from typing import Union

import mmengine.fileio as fileio
import numpy as np
from justpfm import decode_pfm, encode_pfm


def write_pfm(file_name: Union[Path, str], data: np.ndarray, scale: float = 1.0) -> None:
    """Write numpy array to PFM file.

    Args:
        file_name (Union[Path, str]): Output PFM file path
        data (np.ndarray): Input numpy array
        scale (float, optional): Scale factor. Defaults to 1.0.

    Raises:
        ValueError: If scale is 0 or negative, or data format is invalid
    """
    if isinstance(file_name, str):
        file_name = Path(file_name)

    assert file_name.suffix.lower() == '.pfm'

    # Convert data to bytes with scale
    data_bytes = bytes_from_pfm(data, scale)

    # Use fileio to write bytes to file
    fileio.put(data_bytes, file_name)


def read_pfm(file_name: Union[Path, str]) -> np.ndarray:
    """Read PFM file into numpy array.

    Args:
        file_name (Union[Path, str]): Input PFM file path

    Returns:
        np.ndarray: Decoded image data

    Raises:
        ValueError: If file format is invalid
    """
    if isinstance(file_name, str):
        file_name = Path(file_name)

    assert file_name.suffix.lower() == '.pfm'

    # Read bytes from file using fileio
    img_bytes = fileio.get(file_name)

    # Convert bytes to numpy array
    return pfm_from_bytes(img_bytes)


def pfm_from_bytes(img_bytes: Union[bytes, bytearray]) -> np.ndarray:
    """Decode PFM format from byte stream.

    Args:
        img_bytes (Union[bytes, bytearray]): Input byte stream of PFM file

    Returns:
        np.ndarray: Decoded disparity map

    Raises:
        ValueError: If the byte stream is not a valid PFM file
    """
    img = decode_pfm(img_bytes)
    # justPFM keeps a channel axis even for grayscale images.
    return img[..., 0] if img.shape[-1] == 1 else img


def bytes_from_pfm(img: np.ndarray, scale: float = 1.0) -> bytes:
    """Encode a float32 image as PFM bytes with the given header scale."""
    return encode_pfm(img, scale=scale)
