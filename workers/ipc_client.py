"""Unix Domain Socket IPC client + POSIX SHM reader for cinema_engine_server."""

from __future__ import annotations

import mmap
import os
import socket
import struct
import subprocess
import time
from pathlib import Path
from typing import List, Optional

from workers.pb_wire import (
    ClusterInfoResponse,
    LoadModelResponse,
    PrecisionKind,
    RenderShotResponse,
    RpcResponse,
    ShmTensorDesc,
    encode_cluster_info_rpc,
    encode_load_model_rpc,
    encode_render_shot_rpc,
    encode_shutdown_rpc,
)


def read_shm_bytes(desc: ShmTensorDesc) -> bytes:
    """Zero-copy mmap read from `/dev/shm/<shm_name>` created by the C++ engine."""
    shm_rel = desc.shm_name.lstrip("/")
    shm_path = Path("/dev/shm") / shm_rel
    with open(shm_path, "rb") as fh:
        with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            start = desc.byte_offset
            end = start + desc.byte_length
            return mm[start:end]


class EngineIpcClient:
    """Thread-safe-per-connection UDS Protobuf client for `cinema_engine_server`."""

    def __init__(self, socket_path: str | Path, timeout: float = 30.0) -> None:
        self.socket_path = str(socket_path)
        self.timeout = timeout
        self._sock: Optional[socket.socket] = None
        self._req_id = 0

    def connect(self) -> "EngineIpcClient":
        if self._sock is None:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(self.timeout)
            sock.connect(self.socket_path)
            self._sock = sock
        return self

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    def __enter__(self) -> "EngineIpcClient":
        return self.connect()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _call(self, payload: bytes) -> RpcResponse:
        if self._sock is None:
            self.connect()
        assert self._sock is not None
        frame = struct.pack(">I", len(payload)) + payload
        self._sock.sendall(frame)

        len_hdr = self._recv_exact(4)
        (resp_len,) = struct.unpack(">I", len_hdr)
        resp_raw = self._recv_exact(resp_len)
        return RpcResponse.decode(resp_raw)

    def _recv_exact(self, n: int) -> bytes:
        assert self._sock is not None
        chunks = []
        remaining = n
        while remaining > 0:
            part = self._sock.recv(remaining)
            if not part:
                raise ConnectionError("Unexpected EOF from cinema_engine_server")
            chunks.append(part)
            remaining -= len(part)
        return b"".join(chunks)

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def get_cluster_info(self) -> ClusterInfoResponse:
        resp = self._call(encode_cluster_info_rpc(self._next_id()))
        if not resp.ok or resp.cluster_info is None:
            raise RuntimeError(f"ClusterInfo failed: {resp.error}")
        return resp.cluster_info

    def load_model(
        self,
        logical_device_id: int,
        model_id: str,
        lora_ids: Optional[List[str]] = None,
        precision: PrecisionKind = PrecisionKind.BF16,
    ) -> LoadModelResponse:
        resp = self._call(
            encode_load_model_rpc(
                self._next_id(),
                logical_device_id,
                model_id,
                lora_ids or [],
                precision,
            )
        )
        if not resp.ok or resp.load_model is None:
            raise RuntimeError(f"LoadModel failed: {resp.error}")
        return resp.load_model

    def render_shot(
        self,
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
    ) -> RenderShotResponse:
        resp = self._call(
            encode_render_shot_rpc(
                request_id=self._next_id(),
                logical_device_id=logical_device_id,
                shot_id=shot_id,
                shot_type=shot_type,
                stage=stage,
                model_id=model_id,
                lora_ids=lora_ids,
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                frame_count=frame_count,
                fps=fps,
                seed=seed,
                steps=steps,
                cfg_scale=cfg_scale,
                precision=precision,
                output_dir=output_dir,
            )
        )
        if not resp.ok or resp.render_shot is None:
            raise RuntimeError(f"RenderShot failed: {resp.error}")
        return resp.render_shot

    def shutdown(self) -> bool:
        resp = self._call(encode_shutdown_rpc(self._next_id()))
        return bool(resp.ok)


class EngineProcessManager:
    """Context manager to launch and gracefully shut down `cinema_engine_server`."""

    def __init__(
        self,
        binary_path: str | Path,
        socket_path: str | Path,
        topology: str = "rocm_mi250_8gcd_bf16",
    ) -> None:
        self.binary_path = str(binary_path)
        self.socket_path = str(socket_path)
        self.topology = topology
        self._proc: Optional[subprocess.Popen] = None

    def start(self, wait_timeout: float = 5.0) -> None:
        if os.path.exists(self.socket_path):
            os.unlink(self.socket_path)
        self._proc = subprocess.Popen(
            [
                self.binary_path,
                "--socket",
                self.socket_path,
                "--topology",
                self.topology,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.monotonic() + wait_timeout
        while time.monotonic() < deadline:
            if os.path.exists(self.socket_path):
                return
            if self._proc.poll() is not None:
                err = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"cinema_engine_server exited prematurely: {err}")
            time.sleep(0.03)
        raise TimeoutError(f"Timed out waiting for socket {self.socket_path}")

    def stop(self) -> None:
        if self._proc is None:
            return
        try:
            if os.path.exists(self.socket_path):
                with EngineIpcClient(self.socket_path, timeout=2.0) as client:
                    client.shutdown()
            self._proc.wait(timeout=3.0)
        except Exception:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2.0)
            except Exception:
                self._proc.kill()
        finally:
            for stream in (self._proc.stdout, self._proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            if os.path.exists(self.socket_path):
                try:
                    os.unlink(self.socket_path)
                except OSError:
                    pass
            self._proc = None

    def __enter__(self) -> "EngineProcessManager":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
