"""Multi-GPU affinity scheduler, intelligent router, and native C++ IPC/SHM client."""

from workers.ipc_client import EngineIpcClient, EngineProcessManager, read_shm_bytes
from workers.router import RouteDecision, route_shot
from workers.scheduler import RenderJobResult, StageRunSummary, render_storyboard_stage

__all__ = [
    "EngineIpcClient",
    "EngineProcessManager",
    "RenderJobResult",
    "RouteDecision",
    "StageRunSummary",
    "read_shm_bytes",
    "render_storyboard_stage",
    "route_shot",
]
