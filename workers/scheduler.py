"""Concurrent N-logical-GPU model-affinity scheduler with content-addressed caching & QC retry."""

from __future__ import annotations

import hashlib
import json
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, Queue
from typing import Callable, Dict, List, Optional

from qc_and_post.qc import QCReport, evaluate_shot_qc
from schemas.storyboard import RenderStage, Shot, Storyboard
from workers.ipc_client import EngineIpcClient, read_shm_bytes
from workers.router import RouteDecision, route_shot


@dataclass
class RenderJobResult:
    shot_id: str
    stage: str
    logical_device_id: int
    model_id: str
    effective_precision: str
    cache_hit: bool
    attempts: int
    qc_report: QCReport
    needs_human_review: bool
    artifact_path: str
    render_hash: str
    elapsed_ms: int
    source_fps: Optional[int] = None
    source_width: Optional[int] = None
    source_height: Optional[int] = None
    source_frame_count: Optional[int] = None
    video_backend: Optional[str] = None
    rwkv_checkpoint: Optional[str] = None
    artifact_fingerprint: Optional[str] = None
    video_prompt: Optional[str] = None
    video_negative_prompt: Optional[str] = None


def is_better_qc_report(cand_qc: QCReport, best_qc: Optional[QCReport]) -> bool:
    """Return True if `cand_qc` should replace `best_qc`.

    Always prefers a passing report over a failing one regardless of raw score;
    within the same pass/fail status, prefers strictly higher score.
    """
    if best_qc is None:
        return True
    if cand_qc.passed != best_qc.passed:
        return bool(cand_qc.passed)
    return cand_qc.score > best_qc.score


@dataclass
class StageRunSummary:
    project_id: str
    stage: str
    backend: str
    logical_gpu_count: int
    full_precision_bf16_locked: bool
    total_shots: int
    cache_hits: int
    rendered_count: int
    needs_human_review_count: int
    results: List[RenderJobResult] = field(default_factory=list)


def _compute_stage_hash(shot: Shot, stage: RenderStage, route: RouteDecision) -> str:
    raw = json.dumps(
        {
            "shot_hash": shot.content_hash(stage_override=stage),
            "model_id": route.model_id,
            "lora_ids": route.lora_ids,
            "precision": int(route.precision),
            "steps": route.steps,
            "width": route.width,
            "height": route.height,
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:20]


def render_storyboard_stage(
    storyboard: Storyboard,
    socket_path: str | Path,
    project_dir: Path | str,
    stage: RenderStage,
    qc_hook: Optional[Callable[[Shot, bytes, int, int, int], QCReport]] = None,
) -> StageRunSummary:
    """Schedule all shots across all logical GPUs with affinity batching, caching, and QC retries."""
    proj_root = Path(project_dir)
    stage_dir = proj_root / stage.value
    stage_dir.mkdir(parents=True, exist_ok=True)
    cache_index_path = stage_dir / "render_cache.json"

    cache_index: Dict[str, dict] = {}
    if cache_index_path.exists():
        cache_index = json.loads(cache_index_path.read_text(encoding="utf-8"))

    with EngineIpcClient(socket_path) as probe:
        cluster = probe.get_cluster_info()

    num_gpus = max(1, len(cluster.devices))
    device_ids = [d.logical_id for d in cluster.devices] or [0]

    # Route every shot and check content-addressed cache
    pending: List[tuple[Shot, RouteDecision, str]] = []
    results_map: Dict[str, RenderJobResult] = {}
    cache_hits = 0

    for shot in storyboard.shots:
        route = route_shot(
            shot=shot,
            project_meta=storyboard.project_meta,
            stage=stage,
            backend_kind=cluster.backend,
            bf16_locked=cluster.full_precision_bf16_locked,
        )
        rhash = _compute_stage_hash(shot, stage, route)
        cached = cache_index.get(shot.shot_id)
        if (
            cached
            and cached.get("render_hash") == rhash
            and Path(cached.get("artifact_path", "")).exists()
        ):
            cache_hits += 1
            results_map[shot.shot_id] = RenderJobResult(
                shot_id=shot.shot_id,
                stage=stage.value,
                logical_device_id=cached["logical_device_id"],
                model_id=route.model_id,
                effective_precision=cached["effective_precision"],
                cache_hit=True,
                attempts=0,
                qc_report=QCReport.model_validate(cached["qc_report"]),
                needs_human_review=cached["needs_human_review"],
                artifact_path=cached["artifact_path"],
                render_hash=rhash,
                elapsed_ms=0,
            )
        else:
            pending.append((shot, route, rhash))

    # Group pending shots by model affinity so each GPU minimizes weight reloads
    affinity_buckets: Dict[tuple[str, tuple[str, ...]], List[tuple[Shot, RouteDecision, str]]] = {}
    for item in pending:
        affinity_buckets.setdefault(item[1].affinity_key(), []).append(item)

    # Distribute affinity buckets round-robin across per-device queues, plus shared work queue
    per_device_queues: Dict[int, Queue] = {did: Queue() for did in device_ids}
    ordered_buckets = sorted(affinity_buckets.values(), key=len, reverse=True)
    for idx, bucket in enumerate(ordered_buckets):
        target_dev = device_ids[idx % num_gpus]
        for item in bucket:
            per_device_queues[target_dev].put(item)

    # If some GPUs received no full bucket while others have >1 item, rebalance tail items
    if pending:
        all_items = [item for bucket in ordered_buckets for item in bucket]
        if len(all_items) >= num_gpus and any(q.empty() for q in per_device_queues.values()):
            for q in per_device_queues.values():
                while not q.empty():
                    q.get_nowait()
            for idx, item in enumerate(all_items):
                per_device_queues[device_ids[idx % num_gpus]].put(item)

    results_lock = threading.Lock()
    active_cache_updates: Dict[str, dict] = {}

    def worker_loop(logical_id: int) -> None:
        q = per_device_queues[logical_id]
        with EngineIpcClient(socket_path) as client:
            while True:
                try:
                    shot, route, rhash = q.get_nowait()
                except Empty:
                    break

                max_attempts = 1 + shot.render_policy.max_retries
                best_result: Optional[RenderJobResult] = None
                seed = shot.render_policy.seed
                cfg_scale = route.cfg_scale

                client.load_model(
                    logical_device_id=logical_id,
                    model_id=route.model_id,
                    lora_ids=route.lora_ids,
                    precision=route.precision,
                )

                best_attempt_dir: Optional[Path] = None
                attempts_root = stage_dir / ".attempts" / shot.shot_id
                attempts_run = 0

                for attempt in range(1, max_attempts + 1):
                    attempts_run = attempt
                    attempt_dir = attempts_root / f"a{attempt}"
                    attempt_dir.mkdir(parents=True, exist_ok=True)
                    resp = client.render_shot(
                        logical_device_id=logical_id,
                        shot_id=shot.shot_id,
                        shot_type=shot.shot_type.value,
                        stage=stage.value,
                        model_id=route.model_id,
                        lora_ids=route.lora_ids,
                        prompt=shot.prompt,
                        negative_prompt=shot.negative_prompt,
                        width=route.width,
                        height=route.height,
                        frame_count=shot.frame_count,
                        fps=storyboard.project_meta.fps,
                        seed=seed,
                        steps=route.steps,
                        cfg_scale=cfg_scale,
                        precision=route.precision,
                        output_dir=str(attempt_dir),
                    )

                    rgb_bytes = b""
                    kf_w, kf_h = route.width, route.height
                    if resp.keyframe_shm and resp.keyframe_shm.byte_length > 0:
                        rgb_bytes = read_shm_bytes(resp.keyframe_shm)
                        kf_w = resp.keyframe_shm.width
                        kf_h = resp.keyframe_shm.height

                    if qc_hook is not None:
                        qc_rep = qc_hook(shot, rgb_bytes, kf_w, kf_h, attempt)
                    else:
                        qc_rep = evaluate_shot_qc(
                            shot=shot,
                            rgb_bytes=rgb_bytes,
                            width=kf_w,
                            height=kf_h,
                            registry=storyboard.asset_registry,
                            attempt=attempt,
                        )

                    candidate = RenderJobResult(
                        shot_id=shot.shot_id,
                        stage=stage.value,
                        logical_device_id=logical_id,
                        model_id=route.model_id,
                        effective_precision=resp.effective_precision,
                        cache_hit=False,
                        attempts=attempt,
                        qc_report=qc_rep,
                        needs_human_review=not qc_rep.passed,
                        artifact_path=resp.output_artifact_path,
                        render_hash=rhash,
                        elapsed_ms=resp.elapsed_ms,
                    )
                    if is_better_qc_report(qc_rep, best_result.qc_report if best_result else None):
                        best_result = candidate
                        best_attempt_dir = attempt_dir

                    if qc_rep.passed:
                        break

                    # Rotate seed & slightly nudge guidance before retry
                    seed += 101 * attempt
                    cfg_scale = min(12.0, cfg_scale + 0.35)

                assert best_result is not None
                best_result.attempts = attempts_run
                # Publish ONLY the winning attempt's files to canonical stage_dir so disk & report always match
                if best_attempt_dir is not None and best_attempt_dir.exists():
                    src_art = Path(best_result.artifact_path)
                    if src_art.exists():
                        dst_art = stage_dir / src_art.name
                        shutil.copy2(src_art, dst_art)
                        best_result.artifact_path = str(dst_art)
                    for sidecar in best_attempt_dir.iterdir():
                        if sidecar.is_file() and sidecar.name != src_art.name:
                            shutil.copy2(sidecar, stage_dir / sidecar.name)
                shutil.rmtree(attempts_root, ignore_errors=True)
                with results_lock:
                    results_map[shot.shot_id] = best_result
                    active_cache_updates[shot.shot_id] = {
                        "render_hash": rhash,
                        "logical_device_id": best_result.logical_device_id,
                        "effective_precision": best_result.effective_precision,
                        "artifact_path": best_result.artifact_path,
                        "needs_human_review": best_result.needs_human_review,
                        "qc_report": best_result.qc_report.model_dump(mode="json"),
                    }

    if pending:
        with ThreadPoolExecutor(max_workers=num_gpus) as pool:
            futures = [pool.submit(worker_loop, did) for did in device_ids]
            for f in futures:
                f.result()

    cache_index.update(active_cache_updates)
    cache_index_path.write_text(json.dumps(cache_index, indent=2), encoding="utf-8")

    ordered_results = [results_map[s.shot_id] for s in storyboard.shots]
    return StageRunSummary(
        project_id=storyboard.project_meta.project_id,
        stage=stage.value,
        backend=cluster.backend.name.lower(),
        logical_gpu_count=num_gpus,
        full_precision_bf16_locked=cluster.full_precision_bf16_locked,
        total_shots=len(storyboard.shots),
        cache_hits=cache_hits,
        rendered_count=len(pending),
        needs_human_review_count=sum(1 for r in ordered_results if r.needs_human_review),
        results=ordered_results,
    )
