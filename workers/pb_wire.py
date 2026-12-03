"""Zero-dependency Protobuf v3 wire codec matching engine/proto/cinema_engine.proto."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from enum import IntEnum
from typing import List, Optional, Tuple


class BackendKind(IntEnum):
    UNSPECIFIED = 0
    MOCK = 1
    CUDA = 2
    ROCM = 3


class PrecisionKind(IntEnum):
    UNSPECIFIED = 0
    BF16 = 1
    FP8 = 2
    FP16 = 3


def _encode_varint(value: int) -> bytes:
    if value < 0:
        value &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _decode_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    result = 0
    shift = 0
    while pos < len(buf):
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
    raise ValueError("Truncated varint in protobuf stream")


def _signed_i32(val: int) -> int:
    val &= 0xFFFFFFFF
    return val - 0x100000000 if (val & 0x80000000) else val


def _field_varint(field_num: int, val: int) -> bytes:
    if val == 0:
        return b""
    return _encode_varint((field_num << 3) | 0) + _encode_varint(val)


def _field_bytes(field_num: int, data: bytes) -> bytes:
    if not data:
        return b""
    return _encode_varint((field_num << 3) | 2) + _encode_varint(len(data)) + data


def _field_submsg(field_num: int, data: bytes) -> bytes:
    # Always emit oneof/empty submessage explicitly
    return _encode_varint((field_num << 3) | 2) + _encode_varint(len(data)) + data


def _field_str(field_num: int, text: str) -> bytes:
    if not text:
        return b""
    return _field_bytes(field_num, text.encode("utf-8"))


def _field_float(field_num: int, val: float) -> bytes:
    if val == 0.0:
        return b""
    return _encode_varint((field_num << 3) | 5) + struct.pack("<f", val)


def _iter_fields(buf: bytes):
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = _decode_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:
            val, pos = _decode_varint(buf, pos)
            yield field_num, wire_type, val
        elif wire_type == 1:
            yield field_num, wire_type, buf[pos : pos + 8]
            pos += 8
        elif wire_type == 2:
            length, pos = _decode_varint(buf, pos)
            yield field_num, wire_type, buf[pos : pos + length]
            pos += length
        elif wire_type == 5:
            yield field_num, wire_type, buf[pos : pos + 4]
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire_type={wire_type}")


@dataclass
class DeviceNode:
    logical_id: int = 0
    physical_gpu_id: int = 0
    gcd_index: int = 0
    name: str = ""
    total_vram_mb: int = 0
    free_vram_mb: int = 0
    loaded_model_id: str = ""
    default_precision: PrecisionKind = PrecisionKind.UNSPECIFIED

    @classmethod
    def decode(cls, buf: bytes) -> "DeviceNode":
        obj = cls()
        for fnum, _, val in _iter_fields(buf):
            if fnum == 1:
                obj.logical_id = _signed_i32(val)
            elif fnum == 2:
                obj.physical_gpu_id = _signed_i32(val)
            elif fnum == 3:
                obj.gcd_index = _signed_i32(val)
            elif fnum == 4:
                obj.name = val.decode("utf-8", "replace")
            elif fnum == 5:
                obj.total_vram_mb = val
            elif fnum == 6:
                obj.free_vram_mb = val
            elif fnum == 7:
                obj.loaded_model_id = val.decode("utf-8", "replace")
            elif fnum == 8:
                obj.default_precision = PrecisionKind(val)
        return obj


@dataclass
class ShmTensorDesc:
    shm_name: str = ""
    byte_offset: int = 0
    byte_length: int = 0
    width: int = 0
    height: int = 0
    frames: int = 0
    channels: int = 0

    @classmethod
    def decode(cls, buf: bytes) -> "ShmTensorDesc":
        obj = cls()
        for fnum, _, val in _iter_fields(buf):
            if fnum == 1:
                obj.shm_name = val.decode("utf-8", "replace")
            elif fnum == 2:
                obj.byte_offset = val
            elif fnum == 3:
                obj.byte_length = val
            elif fnum == 4:
                obj.width = val
            elif fnum == 5:
                obj.height = val
            elif fnum == 6:
                obj.frames = val
            elif fnum == 7:
                obj.channels = val
        return obj


@dataclass
class ClusterInfoResponse:
    backend: BackendKind = BackendKind.UNSPECIFIED
    engine_version: str = ""
    full_precision_bf16_locked: bool = False
    devices: List[DeviceNode] = field(default_factory=list)

    @classmethod
    def decode(cls, buf: bytes) -> "ClusterInfoResponse":
        obj = cls()
        for fnum, _, val in _iter_fields(buf):
            if fnum == 1:
                obj.backend = BackendKind(val)
            elif fnum == 2:
                obj.engine_version = val.decode("utf-8", "replace")
            elif fnum == 3:
                obj.full_precision_bf16_locked = bool(val)
            elif fnum == 4:
                obj.devices.append(DeviceNode.decode(val))
        return obj


@dataclass
class LoadModelResponse:
    ok: bool = False
    message: str = ""
    cache_hit: bool = False
    vram_used_mb: int = 0

    @classmethod
    def decode(cls, buf: bytes) -> "LoadModelResponse":
        obj = cls()
        for fnum, _, val in _iter_fields(buf):
            if fnum == 1:
                obj.ok = bool(val)
            elif fnum == 2:
                obj.message = val.decode("utf-8", "replace")
            elif fnum == 3:
                obj.cache_hit = bool(val)
            elif fnum == 4:
                obj.vram_used_mb = val
        return obj


@dataclass
class RenderShotResponse:
    ok: bool = False
    message: str = ""
    shot_id: str = ""
    logical_device_id: int = 0
    effective_precision: str = ""
    elapsed_ms: int = 0
    keyframe_shm: Optional[ShmTensorDesc] = None
    output_artifact_path: str = ""

    @classmethod
    def decode(cls, buf: bytes) -> "RenderShotResponse":
        obj = cls()
        for fnum, _, val in _iter_fields(buf):
            if fnum == 1:
                obj.ok = bool(val)
            elif fnum == 2:
                obj.message = val.decode("utf-8", "replace")
            elif fnum == 3:
                obj.shot_id = val.decode("utf-8", "replace")
            elif fnum == 4:
                obj.logical_device_id = _signed_i32(val)
            elif fnum == 5:
                obj.effective_precision = val.decode("utf-8", "replace")
            elif fnum == 6:
                obj.elapsed_ms = val
            elif fnum == 7:
                obj.keyframe_shm = ShmTensorDesc.decode(val)
            elif fnum == 8:
                obj.output_artifact_path = val.decode("utf-8", "replace")
        return obj


@dataclass
class RpcResponse:
    request_id: int = 0
    ok: bool = False
    error: str = ""
    cluster_info: Optional[ClusterInfoResponse] = None
    load_model: Optional[LoadModelResponse] = None
    render_shot: Optional[RenderShotResponse] = None
    shutdown_ok: Optional[bool] = None

    @classmethod
    def decode(cls, buf: bytes) -> "RpcResponse":
        obj = cls()
        for fnum, _, val in _iter_fields(buf):
            if fnum == 1:
                obj.request_id = val
            elif fnum == 2:
                obj.ok = bool(val)
            elif fnum == 3:
                obj.error = val.decode("utf-8", "replace")
            elif fnum == 4:
                obj.cluster_info = ClusterInfoResponse.decode(val)
            elif fnum == 5:
                obj.load_model = LoadModelResponse.decode(val)
            elif fnum == 6:
                obj.render_shot = RenderShotResponse.decode(val)
            elif fnum == 7:
                # ShutdownResponse { bool ok = 1; }
                shut_ok = False
                for sf, _, sv in _iter_fields(val):
                    if sf == 1:
                        shut_ok = bool(sv)
                obj.shutdown_ok = shut_ok
        return obj


def encode_cluster_info_rpc(request_id: int) -> bytes:
    return _field_varint(1, request_id) + _field_submsg(2, b"")


def encode_shutdown_rpc(request_id: int) -> bytes:
    return _field_varint(1, request_id) + _field_submsg(5, b"")


def encode_load_model_rpc(
    request_id: int,
    logical_device_id: int,
    model_id: str,
    lora_ids: List[str],
    precision: PrecisionKind,
) -> bytes:
    inner = bytearray()
    inner.extend(_field_varint(1, logical_device_id))
    inner.extend(_field_str(2, model_id))
    for lid in lora_ids:
        inner.extend(_field_str(3, lid))
    inner.extend(_field_varint(4, int(precision)))
    return _field_varint(1, request_id) + _field_submsg(3, bytes(inner))


def encode_render_shot_rpc(
    request_id: int,
    logical_device_id: int,
    shot_id: str,
    shot_type: str,
    stage: str,
    model_id: str,
    lora_ids: List[str],
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    frame_count: int,
    fps: int,
    seed: int,
    steps: int,
    cfg_scale: float,
    precision: PrecisionKind,
    output_dir: str,
) -> bytes:
    inner = bytearray()
    inner.extend(_field_varint(1, logical_device_id))
    inner.extend(_field_str(2, shot_id))
    inner.extend(_field_str(3, shot_type))
    inner.extend(_field_str(4, stage))
    inner.extend(_field_str(5, model_id))
    for lid in lora_ids:
        inner.extend(_field_str(6, lid))
    inner.extend(_field_str(7, prompt))
    inner.extend(_field_str(8, negative_prompt))
    inner.extend(_field_varint(9, width))
    inner.extend(_field_varint(10, height))
    inner.extend(_field_varint(11, frame_count))
    inner.extend(_field_varint(12, fps))
    inner.extend(_field_varint(13, seed))
    inner.extend(_field_varint(14, steps))
    inner.extend(_field_float(15, cfg_scale))
    inner.extend(_field_varint(16, int(precision)))
    inner.extend(_field_str(17, output_dir))
    return _field_varint(1, request_id) + _field_submsg(4, bytes(inner))
