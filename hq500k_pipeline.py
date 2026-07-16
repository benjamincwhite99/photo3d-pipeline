"""Clean video-to-model entry point for the measured classical HQ 500K path.

This module intentionally owns only orchestration and reproducibility.  It
reuses the qualified reconstruction engines in ``reconstruction_pipeline`` and
the classical Stage 2 stack, but excludes the hybrid research graph and the
legacy texture/package tail that does not feed the accepted 500K geometry.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import sys
import time
import traceback
from typing import Any

import reconstruction_pipeline as engine


BASELINE_VERSION = "classical-hq500k-v1"
IMMUTABLE_REFERENCE_JOB = "stage2-phoenix-core-v1-20260715"
IMMUTABLE_REFERENCE_RUN = "phoenix-core-hq500k-v1"
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")

REFERENCE_RESULT = {
    "input_sha256": "fd4d9184c85462a20b36c1d4f1294cd50f183a0ac06531cfd95be41d104bff45",
    "stl_sha256": "5078c2fc6f019d2d1095b8aec6f30b9ea0487d465b7594940a1481f9112a9acf",
    "glb_sha256": "0e45eaa06bead47d47cfb39546ff5c57e7f6fed0dcf9f41b28fa8e10433397ac",
    "triangles": 500_000,
    "mean_held_out_iou": 0.7794807,
    "mean_boundary_px": 4.106093,
}

EXPECTED_DETAIL_STRICT = {
    "patch_match": {
        "PatchMatchStereo.window_radius": 7,
        "PatchMatchStereo.num_samples": 25,
        "PatchMatchStereo.num_iterations": 7,
    },
    "fusion": {
        "StereoFusion.max_reproj_error": 1.5,
        "StereoFusion.max_depth_error": 0.005,
        "StereoFusion.max_normal_error": 5,
    },
}

# The last parent output consumed by classical Stage 2 is
# mesh/filled_highpoly.ply.  Decimation, texturing, preview, and legacy package
# stages are deliberately absent because none feed the accepted candidate.
PARENT_GRAPH = (
    "ValidateInput",
    "ExtractVideoFrames",
    "ScoreImages",
    "SelectBestFrames",
    "NormalizeImages",
    "RunSfM",
    "RunBundleAdjustment",
    "GenerateSparseCloud",
    "RunDenseReconstruction",
    "GenerateMasks",
    "FuseDepthMaps",
    "GenerateMesh",
    "CleanMesh",
    "RemoveArtifacts",
    "FillHoles",
    "RunStage2Core",
)

STAGE2_GRAPH = (
    "capture_audit",
    "keyframe_sfm",
    "auxiliary_registration",
    "native_patch_views",
    "temporal_restore",
    "dense_candidates",
    "surface_evidence",
    "master_sdf",
    "prior_completion",
    "adaptive_extract",
    "record_only_evaluation",
)

BASELINE_STAGE2_SOURCES = (
    "__init__.py",
    "adaptive_mesh.py",
    "artifacts.py",
    "backends/__init__.py",
    "backends/base.py",
    "cameras.py",
    "capture_audit.py",
    "classical_stack.py",
    "colmap_evidence.py",
    "contracts.py",
    "dense_workspace.py",
    "evaluation.py",
    "evidence.py",
    "frame_selection.py",
    "master_sdf.py",
    "max_stack.py",
    "rendering.py",
    "runner.py",
    "surface_fit.py",
)


class BaselineError(RuntimeError):
    pass


def hash_file(path: str | Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_params(run_id: str) -> dict[str, Any]:
    return {
        "tier": "print",
        "surface": "auto",
        "target_size_mm": 100.0,
        "dense_profile": "detail_strict",
        "sam2_carve_profile": "off",
        "base_cap": "off",
        "coverage_selection": "off",
        "stage2_lossless_frames": True,
        "stage2_run_id": run_id,
        "stage2_profile": BASELINE_VERSION,
        "stage2_execute": True,
        "stage2_native_max": 1600,
        "stage2_base_triangles": 500_000,
        "stage2_target_triangles": 500_000,
        "stage2_evidence_per_view": 12_000,
        "stage2_sdf_resolution": 256,
        "stage2_evaluation_max_size": 512,
        "stage2_known_distance_mm": None,
        "stage2_scale_point_a": None,
        "stage2_scale_point_b": None,
        "stage2_scale_uncertainty_mm": None,
        "stage2_code_paths": list(BASELINE_STAGE2_SOURCES),
    }


def canonical_stages() -> list[tuple[str, Any]]:
    functions = {
        "ValidateInput": engine.validate_input,
        "ExtractVideoFrames": engine.extract_video_frames,
        "ScoreImages": engine.score_images,
        "SelectBestFrames": engine.select_best_frames,
        "NormalizeImages": engine.normalize_images,
        "RunSfM": engine.run_sfm,
        "RunBundleAdjustment": engine.run_bundle_adjustment,
        "GenerateSparseCloud": engine.generate_sparse_cloud,
        "RunDenseReconstruction": engine.run_dense_reconstruction,
        "GenerateMasks": engine.generate_masks,
        "FuseDepthMaps": engine.fuse_depth_maps,
        "GenerateMesh": engine.generate_mesh,
        "CleanMesh": engine.clean_mesh,
        "RemoveArtifacts": engine.remove_artifacts,
        "FillHoles": engine.fill_holes,
        "RunStage2Core": engine.run_stage2_core,
    }
    return [(name, functions[name]) for name in PARENT_GRAPH]


def source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parent
    stage2 = root / "colmap-trellis" / "stage2"
    paths = [root / "hq500k_pipeline.py", root / "reconstruction_pipeline.py",
             root / "mesh_metrics.py", root / "render_glb.py"]
    paths.extend(stage2 / relative for relative in BASELINE_STAGE2_SOURCES)
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise BaselineError(f"baseline source closure is incomplete: {missing}")
    return {path.relative_to(root).as_posix(): hash_file(path) for path in paths}


def _json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    temporary.replace(path)


def preflight(input_video: Path, job_dir: Path, run_id: str,
              resume: bool, expected_input_sha256: str | None = None) -> dict[str, Any]:
    input_video = input_video.resolve()
    job_dir = job_dir.resolve()
    if not input_video.is_file():
        raise BaselineError(f"input video is missing: {input_video}")
    if input_video.suffix.lower() not in engine.VIDEO_EXTS:
        raise BaselineError(f"input must be one ordinary video, got: {input_video.suffix}")
    if not RUN_ID_RE.fullmatch(run_id):
        raise BaselineError("run ID must use only letters, numbers, hyphens, and underscores")
    if job_dir.name == IMMUTABLE_REFERENCE_JOB or run_id == IMMUTABLE_REFERENCE_RUN:
        raise BaselineError("the known-good Phoenix job and run are immutable; choose new IDs")
    if job_dir.exists() and not resume:
        raise BaselineError(f"job directory exists; choose a new path or pass --resume: {job_dir}")

    actual_input_hash = hash_file(input_video)
    if expected_input_sha256 and actual_input_hash.lower() != expected_input_sha256.lower():
        raise BaselineError(
            f"input hash mismatch: expected {expected_input_sha256.lower()}, got {actual_input_hash}")
    if engine.DENSE_PROFILES.get("detail_strict") != EXPECTED_DETAIL_STRICT:
        raise BaselineError("detail_strict settings drifted from the HQ 500K baseline")
    tier = engine.TIERS.get("print", {})
    expected_tier = {"dense_max": 1600, "poisson_depth": 10, "export_tris": 500_000}
    drift = {key: (tier.get(key), value) for key, value in expected_tier.items()
             if tier.get(key) != value}
    if drift:
        raise BaselineError(f"print-tier settings drifted from the HQ baseline: {drift}")
    if tuple(name for name, _ in canonical_stages()) != PARENT_GRAPH:
        raise BaselineError("canonical parent graph is incomplete")

    tools = {name: shutil.which(name) for name in ("ffmpeg", "ffprobe", "colmap")}
    missing = [name for name, path in tools.items() if not path]
    if missing:
        raise BaselineError(f"qualified runtime tools are missing: {missing}")
    return {
        "input": str(input_video),
        "input_sha256": actual_input_hash,
        "job_dir": str(job_dir),
        "run_id": run_id,
        "tools": tools,
    }


def build_spec(preflight_result: dict[str, Any]) -> dict[str, Any]:
    run_id = preflight_result["run_id"]
    hashes = source_hashes()
    return {
        "schema_version": 1,
        "baseline_version": BASELINE_VERSION,
        "input": preflight_result["input"],
        "input_sha256": preflight_result["input_sha256"],
        "job_dir": preflight_result["job_dir"],
        "run_id": run_id,
        "params": canonical_params(run_id),
        "parent_graph": list(PARENT_GRAPH),
        "stage2_graph": list(STAGE2_GRAPH),
        "geometry_authority": "measured COLMAP dense cloud plus screened Poisson",
        "accepted_parent_surface": "mesh/filled_highpoly.ply",
        "source": {
            "files": hashes,
            "sha256": sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
        },
        "reference_result": REFERENCE_RESULT,
        "runtime_tools": preflight_result["tools"],
    }


def prepare_job(input_video: Path, job_dir: Path, spec: dict[str, Any], resume: bool) -> None:
    input_video = input_video.resolve()
    job_dir = job_dir.resolve()
    spec_path = job_dir / "metadata" / "hq500k_baseline_spec.json"
    if job_dir.exists():
        if not resume:
            raise BaselineError(f"job directory already exists: {job_dir}")
        if not spec_path.is_file():
            raise BaselineError("resume requires a job created by hq500k_pipeline.py")
        previous = json.loads(spec_path.read_text())
        immutable = ("baseline_version", "input_sha256", "run_id", "params",
                     "parent_graph", "stage2_graph", "source")
        changed = [key for key in immutable if previous.get(key) != spec.get(key)]
        if changed:
            raise BaselineError(f"baseline spec is immutable; changed fields: {changed}")
    else:
        job_dir.mkdir(parents=True)

    raw = job_dir / "raw"
    raw.mkdir(exist_ok=True)
    destination = raw / input_video.name
    if destination.exists():
        if hash_file(destination) != spec["input_sha256"]:
            raise BaselineError(f"existing raw input differs from the pinned capture: {destination}")
    elif input_video != destination:
        shutil.copy2(input_video, destination)
    _json_write(spec_path, spec)


def _cached_stage(ctx: engine.Ctx, manifests: Path, name: str) -> bool:
    path = manifests / f"{name}.json"
    if not path.is_file():
        return False
    value = json.loads(path.read_text())
    if value.get("status") != "succeeded":
        return False
    if not all((ctx.job_dir / output).exists() for output in value.get("outputs", [])):
        return False
    ctx.stage_status[name] = "cached"
    ctx.metrics[name] = value.get("metrics", {})
    ctx.timings[name] = float(value.get("duration_s", 0.0))
    if name == "ValidateInput":
        ctx.input_type = ctx.metrics[name].get("input_type")
        validation = json.loads((ctx.job_dir / "metadata" / "validation.json").read_text())
        ctx.video_path = Path(validation["video"]) if validation.get("video") else None
    if name == "SelectBestFrames":
        engine._bootstrap_stage2(ctx)
    return True


def run_baseline(job_dir: Path, params: dict[str, Any]) -> tuple[dict[str, Any], str]:
    ctx = engine.Ctx(job_dir, params)
    manifests = ctx.d("metadata", "manifests")
    status, error, dirty = "complete", None, False
    started = time.time()
    stages = canonical_stages()

    for index, (name, function) in enumerate(stages):
        if name == "ExtractVideoFrames" and ctx.input_type != "video":
            ctx.stage_status[name] = "skipped"
            continue
        if not dirty and _cached_stage(ctx, manifests, name):
            print(f"[{index + 1:02d}/{len(stages):02d}] {name}: cached", flush=True)
            continue

        print(f"[{index + 1:02d}/{len(stages):02d}] {name}: running", flush=True)
        ctx.done_pct = 100.0 * index / len(stages)
        stage_started = time.time()
        result: Any
        attempt = 0
        while True:
            try:
                result = function(ctx) or {}
                break
            except engine.StageError as exc:
                attempt += 1
                if exc.transient and attempt < 2:
                    engine._degrade(ctx, name)
                    continue
                result = exc
                break
            except Exception:
                result = engine.StageError(
                    "E999", "Something went wrong processing your capture.",
                    dev=traceback.format_exc()[-6000:])
                log = ctx.d("logs") / f"{name}.log"
                with log.open("a") as stream:
                    stream.write(f"\n{result.dev}\n")
                break
        ctx.timings[name] = round(time.time() - stage_started, 1)

        if isinstance(result, engine.StageError):
            ctx.errors.append({"stage": name, "code": result.code,
                               "user_message": result.user_message, "dev": result.dev})
            if name == "GenerateMasks":
                ctx.stage_status[name] = "failed_nonfatal"
                ctx.warn(result.user_message)
                dirty = True
                continue
            ctx.stage_status[name] = "failed"
            status = "failed"
            error = {"stage": name, "code": result.code,
                     "user_message": result.user_message}
            break

        ctx.stage_status[name] = "succeeded"
        ctx.metrics[name] = {key: value for key, value in result.items() if key != "outputs"}
        engine.jwrite(manifests / f"{name}.json", {
            "stage": name,
            "status": "succeeded",
            "outputs": result.get("outputs", []),
            "metrics": ctx.metrics[name],
            "duration_s": ctx.timings[name],
        })
        if name == "SelectBestFrames":
            engine._bootstrap_stage2(ctx)
        dirty = True

    if status == "complete" and ctx.warnings:
        status = "complete_with_warnings"
    try:
        quality = engine.generate_quality_report(ctx, status, error)
    except Exception as exc:
        quality = {"status": status, "report_error": str(exc)}
    engine.jwrite(ctx.job_dir / "reports" / "job.json", {
        "status": status,
        "error": error,
        "total_wall_s": round(time.time() - started, 1),
        "baseline_version": BASELINE_VERSION,
    })
    return {"quality": quality, "stage_status": ctx.stage_status,
            "timings_s": ctx.timings, "error": error}, status


def verify_result(job_dir: Path, run_id: str) -> dict[str, Any]:
    run = job_dir / "stage2" / "runs" / run_id
    summary_path = run / "summary.json"
    if not summary_path.is_file():
        raise BaselineError(f"Stage 2 summary is missing: {summary_path}")
    summary = json.loads(summary_path.read_text())
    candidate_id = summary["candidate_id"]
    adaptive = json.loads((run / "steps" / "adaptive_extract" / "step.json").read_text())
    evaluation = json.loads((run / "metrics" / f"{candidate_id}.json").read_text())
    exports = {name: run / relative for name, relative in summary["exports"].items()}
    missing = [str(path) for path in exports.values() if not path.is_file()]
    if missing:
        raise BaselineError(f"final exports are missing: {missing}")

    integrity = evaluation.get("metrics", {}).get("print_integrity", {})
    violations = []
    triangles = adaptive.get("metrics", {}).get("triangles")
    if triangles != 500_000:
        violations.append(f"expected 500000 triangles, got {triangles}")
    if not integrity.get("watertight"):
        violations.append("final mesh is not watertight")
    if not integrity.get("winding_consistent"):
        violations.append("final mesh winding is inconsistent")
    if integrity.get("components") != 1:
        violations.append(f"expected one component, got {integrity.get('components')}")

    held_out = evaluation.get("metrics", {}).get("held_out", {})
    if len(held_out) < 2:
        violations.append(f"expected at least two held-out evaluations, got {len(held_out)}")
    if not evaluation.get("metrics", {}).get("leakage_free"):
        violations.append("held-out leakage audit did not pass")
    if violations:
        raise BaselineError("HQ 500K verification failed: " + "; ".join(violations))
    ious = [value["silhouette_iou"] for value in held_out.values()
            if value.get("silhouette_iou") is not None]
    boundaries = [value["boundary_distance_px"] for value in held_out.values()
                  if value.get("boundary_distance_px") is not None]
    return {
        "candidate_id": candidate_id,
        "triangles": triangles,
        "print_integrity": integrity,
        "held_out_views": len(held_out),
        "mean_held_out_iou": sum(ious) / len(ious) if ious else None,
        "mean_boundary_px": sum(boundaries) / len(boundaries) if boundaries else None,
        "exports": {name: {"path": str(path), "sha256": hash_file(path)}
                    for name, path in exports.items()},
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the clean measured COLMAP -> Stage 2 HQ 500K baseline.")
    parser.add_argument("--input", required=True, type=Path,
                        help="one ordinary phone video")
    parser.add_argument("--job-dir", required=True, type=Path,
                        help="new isolated job directory")
    parser.add_argument("--run-id", required=True,
                        help="new immutable Stage 2 run ID")
    parser.add_argument("--resume", action="store_true",
                        help="resume only if the pinned baseline spec and source hashes match")
    parser.add_argument("--expected-input-sha256",
                        help="optional fail-closed capture hash")
    parser.add_argument("--plan", action="store_true",
                        help="validate and print the resolved plan without writing or running")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        checked = preflight(args.input, args.job_dir, args.run_id, args.resume,
                            args.expected_input_sha256)
        spec = build_spec(checked)
        if args.plan:
            print(json.dumps(spec, indent=2, sort_keys=True))
            return 0
        prepare_job(args.input, args.job_dir, spec, args.resume)
        execution, status = run_baseline(args.job_dir.resolve(), spec["params"])
        if status not in {"complete", "complete_with_warnings"}:
            _json_write(args.job_dir.resolve() / "reports" / "hq500k_baseline.json", {
                "spec": spec, "execution": execution, "verified": None, "status": status})
            raise BaselineError(f"baseline execution failed: {execution['error']}")
        verified = verify_result(args.job_dir.resolve(), args.run_id)
        report = {"spec": spec, "execution": execution, "verified": verified,
                  "status": status}
        _json_write(args.job_dir.resolve() / "reports" / "hq500k_baseline.json", report)
        print(json.dumps(verified, indent=2, sort_keys=True))
        return 0
    except (BaselineError, ValueError, OSError) as exc:
        print(f"HQ500K ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
