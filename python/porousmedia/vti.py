from __future__ import annotations

import base64
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


_VTK_TYPES: dict[str, str] = {
    "Float32": "f4",
    "Float64": "f8",
    "Int8": "i1",
    "UInt8": "u1",
    "Int16": "i2",
    "UInt16": "u2",
    "Int32": "i4",
    "UInt32": "u4",
    "Int64": "i8",
    "UInt64": "u8",
}


def _decode_base64_segments(text: str) -> bytes:
    compact = re.sub(r"\s+", "", text).lstrip("_")
    segments = re.findall(r"[A-Za-z0-9+/]+={0,2}", compact)
    if not segments or "".join(segments) != compact:
        raise ValueError("VTI binary DataArray contains invalid base64 characters")
    return b"".join(base64.b64decode(segment, validate=True) for segment in segments)


def _decode_inline_binary(text: str, *, byte_order: str, header_type: str) -> bytes:
    raw = _decode_base64_segments(text)
    if header_type not in _VTK_TYPES:
        raise ValueError(f"unsupported VTI header type: {header_type!r}")
    header_dtype = np.dtype((">" if byte_order == "BigEndian" else "<") + _VTK_TYPES[header_type])
    header_size = header_dtype.itemsize
    if len(raw) < header_size:
        raise ValueError("VTI binary DataArray is shorter than its length header")
    payload_size = int(np.frombuffer(raw[:header_size], dtype=header_dtype, count=1)[0])
    payload = raw[header_size : header_size + payload_size]
    if len(payload) != payload_size or header_size + payload_size != len(raw):
        raise ValueError("VTI binary DataArray length header does not match its payload")
    return payload


def read_vti_array(path: str | Path, array_name: str | None = None) -> np.ndarray:
    """Read an ImageData point array from VTK XML (ASCII, inline binary, or appended)."""
    source = Path(path)
    root = ET.parse(source).getroot()
    image = root.find(".//ImageData")
    if image is None:
        raise ValueError(f"{source} has no ImageData element")

    extent = image.attrib.get("WholeExtent")
    if extent is None:
        raise ValueError(f"{source} has no WholeExtent")
    bounds = [int(value) for value in extent.split()]
    if len(bounds) != 6:
        raise ValueError(f"invalid VTI WholeExtent: {extent!r}")
    nx, ny, nz = (
        bounds[1] - bounds[0] + 1,
        bounds[3] - bounds[2] + 1,
        bounds[5] - bounds[4] + 1,
    )
    if min(nx, ny, nz) <= 0:
        raise ValueError(f"VTI WholeExtent has an empty dimension: {extent!r}")

    arrays = image.findall(".//PointData/DataArray")
    if array_name is None:
        if not arrays:
            raise ValueError(f"{source} contains no PointData arrays")
        selected = arrays[0]
    else:
        selected = next((node for node in arrays if node.attrib.get("Name") == array_name), None)
        if selected is None:
            raise ValueError(f"{source} contains no PointData array named {array_name!r}")

    vtk_type = selected.attrib.get("type")
    if vtk_type not in _VTK_TYPES:
        raise ValueError(f"unsupported VTK scalar type: {vtk_type!r}")
    byte_order = root.attrib.get("byte_order", "LittleEndian")
    if byte_order not in {"LittleEndian", "BigEndian"}:
        raise ValueError(f"unsupported VTI byte order: {byte_order!r}")
    endian = ">" if byte_order == "BigEndian" else "<"
    value_dtype = np.dtype(endian + _VTK_TYPES[vtk_type])
    fmt = selected.attrib.get("format", "ascii").lower()

    if fmt == "ascii":
        values = np.fromstring(selected.text or "", sep=" ", dtype=value_dtype)
    elif fmt == "binary":
        payload = _decode_inline_binary(
            selected.text or "",
            byte_order=byte_order,
            header_type=root.attrib.get("header_type", "UInt32"),
        )
        values = np.frombuffer(payload, dtype=value_dtype)
    elif fmt == "appended":
        appended = root.find(".//AppendedData")
        if appended is None or appended.text is None:
            raise ValueError(f"{source} has an appended array but no AppendedData payload")
        raw = _decode_base64_segments(appended.text)
        offset = int(selected.attrib.get("offset", "0"))
        header_type = root.attrib.get("header_type", "UInt32")
        if header_type not in _VTK_TYPES:
            raise ValueError(f"unsupported VTI header type: {header_type!r}")
        header_dtype = np.dtype(endian + _VTK_TYPES[header_type])
        header_end = offset + header_dtype.itemsize
        if offset < 0 or header_end > len(raw):
            raise ValueError("VTI appended array offset is outside its data block")
        payload_size = int(np.frombuffer(raw[offset:header_end], dtype=header_dtype, count=1)[0])
        payload = raw[header_end : header_end + payload_size]
        if len(payload) != payload_size:
            raise ValueError("VTI appended array length header exceeds its data block")
        values = np.frombuffer(payload, dtype=value_dtype)
    else:
        raise ValueError(f"unsupported VTI DataArray format: {fmt!r}")

    expected = nx * ny * nz
    if values.size != expected:
        raise ValueError(f"{source} array has {values.size} values; extent requires {expected}")
    # VTK stores x as the fastest-changing index; this matches MATLAB reshape([nx,ny,nz]).
    return values.reshape((nx, ny, nz), order="F")
