"""
Local control-panel server for reconstruction_pipeline.py.

Runs inside the WSL Ubuntu-24.04 worker, but always executes THIS repo's own
reconstruction_pipeline.py (the file you actually edit, at
Path(__file__).parent.parent) rather than the separate ~/photo3d-pipeline
checkout — every job run re-reads the file from disk, so algorithm edits take
effect on the very next run with no copy/sync/restart step. Only the
environment (interpreter + venv with colmap/openmvs/torch, job storage) comes
from ~/photo3d-pipeline. Never imports pipeline internals for anything other
than read-only config (TIERS, file-extension sets), reloaded on every request
that needs them so the UI can't show stale tiers either.
"""

import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from pathlib import Path
from queue import Queue, Empty

from flask import Flask, Response, abort, jsonify, request, send_file, send_from_directory
from werkzeug.utils import secure_filename

# Set once this server is reachable from the internet (via ngrok) so the
# printbridge site's Supabase Edge Function proxy can reach /api/* — every
# other caller (including a browser hitting the tunnel URL directly) gets
# rejected. Never commit a real value; export it in the shell that launches
# this server, e.g. `export WORKER_API_KEY=...` before `python server.py`.
WORKER_API_KEY = os.environ.get("WORKER_API_KEY")
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}

PIPELINE_DIR = Path(__file__).resolve().parent.parent  # this repo, e.g. .../3d Model Pipeline Worker
PIPELINE_SCRIPT = PIPELINE_DIR / "reconstruction_pipeline.py"

REPO_DIR = Path.home() / "photo3d-pipeline"  # environment only: venv, job storage
PIPELINE_PYTHON = REPO_DIR / ".venv" / "bin" / "python"
JOBS_DIR = REPO_DIR / "jobs"
UPLOADS_DIR = REPO_DIR / "gui_uploads"
WIN_OUTPUTS_DIR = Path("/mnt/c/Users/Ben/Desktop/3d Model Pipeline Worker/outputs")
WSL_DISTRO = "Ubuntu-24.04"
# OpenMVS's TextureMesh/InterfaceCOLMAP live here (WORKER-SETUP.md step 5) and are
# normally reached via a ~/.bashrc PATH export -- which this server's own launch
# environment may or may not have sourced. Setting it explicitly for the job
# subprocess avoids a silent fallback to vertex-color texturing (score ~64 vs ~91)
# if the server process itself started without that PATH entry.
OPENMVS_BIN = "/opt/openmvs/build/bin"
ALLOWED_SUBDIRS = {"preview", "exports", "reports", "metadata", "logs"}

sys.path.insert(0, str(PIPELINE_DIR))
import reconstruction_pipeline as pipeline  # noqa: E402  (read-only: TIERS + ext sets)


def live_pipeline():
    """Reload from disk so config (TIERS, extensions) reflects the current
    file even if it changed since the server started — no restart needed."""
    importlib.reload(pipeline)
    return pipeline

app = Flask(__name__, static_folder="static", static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024 * 1024  # 2GB — bounds upload size once reachable publicly


@app.before_request
def _require_worker_key():
    # Local-only endpoints (the Edge-window GUI hitting 127.0.0.1) stay open;
    # only /api/* needs gating since that's the surface the public ngrok
    # tunnel + Supabase proxy actually exercise.
    if not request.path.startswith("/api/"):
        return
    if not WORKER_API_KEY:
        return  # no key configured (pure local use) — behave as before
    if request.host.split(":", 1)[0].lower() in LOCAL_HOSTS:
        return
    if request.headers.get("X-Worker-Key") != WORKER_API_KEY:
        abort(401)


JOBS = {}
JOBS_LOCK = threading.Lock()

LINE_RE = re.compile(r"^\[\s*([\d.]+)%\]\s+(.*)$")


class Job:
    def __init__(self, job_id, tier, surface, input_path, profiles=None):
        self.id = job_id
        self.tier = tier
        self.surface = surface
        self.input_path = input_path
        self.profiles = profiles or {}
        self.lines = []
        self.pct = 0.0
        self.stage = ""
        self.stage_label = ""
        self.status = "running"
        self.error = None
        self.score = None
        self.badge = None
        self.started_at = time.time()
        self.ended_at = None
        self.returncode = None
        self.subscribers = []
        self.lock = threading.Lock()

    def publish(self, event):
        with self.lock:
            subs = list(self.subscribers)
        for q in subs:
            q.put(event)


def parse_line(line: str) -> dict:
    m = LINE_RE.match(line)
    if not m:
        return {}
    pct, rest = float(m.group(1)), m.group(2)
    out = {"pct": pct}
    if rest.startswith("job "):
        return out  # final summary line; real status comes from reports/job.json
    stage_name = rest.split(":", 1)[0].split(" —", 1)[0].strip()
    if stage_name:
        out["stage"] = stage_name
    m2 = re.search(r"—\s+(.+?)\s+\.\.\.$", rest)
    if m2:
        out["stage_label"] = m2.group(1)
    return out


def job_snapshot(job: Job) -> dict:
    elapsed = (job.ended_at or time.time()) - job.started_at
    eta = None
    if job.status == "running" and job.pct and job.pct > 1:
        eta = elapsed * (100 - job.pct) / job.pct
    return {
        "id": job.id, "tier": job.tier, "surface": job.surface,
        "profiles": job.profiles,
        "pct": job.pct, "stage": job.stage, "stage_label": job.stage_label,
        "status": job.status, "error": job.error,
        "elapsed_s": elapsed, "eta_s": eta,
        "score": job.score, "badge": job.badge,
    }


def finalize_job(job: Job):
    jdir = JOBS_DIR / job.id
    status, error = ("error", None)
    try:
        jj = json.loads((jdir / "reports" / "job.json").read_text())
        status, error = jj.get("status", "error"), jj.get("error")
    except (OSError, json.JSONDecodeError):
        pass
    score = badge = None
    try:
        qu = json.loads((jdir / "reports" / "quality_user.json").read_text())
        score, badge = qu.get("score"), qu.get("badge")
    except (OSError, json.JSONDecodeError):
        pass
    job.status, job.error, job.score, job.badge = status, error, score, badge


def run_job_process(job: Job):
    cmd = [str(PIPELINE_PYTHON), str(PIPELINE_SCRIPT),
           "--input", str(job.input_path),
           "--job-dir", f"jobs/{job.id}",
           "--tier", job.tier, "--surface", job.surface,
           "--dense-profile", job.profiles.get(
               "dense_profile", pipeline.DEFAULT_DENSE_PROFILE),
           "--sam2-carve-profile", job.profiles.get("sam2_carve_profile", "off"),
           "--base-cap", job.profiles.get("base_cap", "off"),
           "--coverage-selection", job.profiles.get("coverage_selection", "off")]
    env = {**os.environ, "PATH": f"{OPENMVS_BIN}:{os.environ.get('PATH', '')}"}
    try:
        proc = subprocess.Popen(cmd, cwd=str(REPO_DIR), stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    except OSError as e:
        job.status, job.error, job.ended_at = "error", str(e), time.time()
        job.publish({"type": "end"})
        return

    for raw_line in proc.stdout:
        line = raw_line.rstrip("\n")
        parsed = parse_line(line)
        with job.lock:
            job.lines.append(line)
            if "pct" in parsed:
                job.pct = parsed["pct"]
            if parsed.get("stage"):
                job.stage = parsed["stage"]
            if parsed.get("stage_label"):
                job.stage_label = parsed["stage_label"]
        job.publish({"type": "log", "line": line})

    proc.wait()
    job.returncode = proc.returncode
    job.ended_at = time.time()
    finalize_job(job)
    job.publish({"type": "end"})


def slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip()).strip("-").lower()
    return s


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/config")
def config():
    p = live_pipeline()
    return jsonify(
        tiers=p.TIERS,
        dense_profiles=p.DENSE_PROFILES,
        sam2_carve_profiles=p.SAM2_CARVE_PROFILES,
        base_cap_modes=sorted(p.BASE_CAP_MODES),
        coverage_selection_modes=sorted(p.COVERAGE_SELECTION_MODES),
        surface_options=[
            {"value": "auto", "label": "Auto", "help": "current default behavior"},
            {"value": "smooth", "label": "Smooth",
             "help": "heavy Taubin smoothing, no detail transfer — good for leather/plastic"},
            {"value": "detailed", "label": "Detailed", "help": "preserve high-frequency surface detail"},
        ],
    )


@app.route("/api/upload", methods=["POST"])
def upload():
    files = request.files.getlist("files")
    if not files:
        return jsonify(error="No files received."), 400

    p = live_pipeline()
    upload_id = uuid.uuid4().hex[:12]
    dest_dir = UPLOADS_DIR / upload_id
    dest_dir.mkdir(parents=True, exist_ok=True)

    saved = []
    for f in files:
        name = secure_filename(f.filename) or "file"
        path = dest_dir / name
        f.save(path)
        saved.append(path)

    if len(saved) == 1 and saved[0].suffix.lower() in p.VIDEO_EXTS:
        input_path, kind = saved[0], "video"
    elif len(saved) == 1 and saved[0].suffix.lower() == ".zip":
        input_path, kind = saved[0], "photos-zip"
    elif all(f.suffix.lower() in p.PHOTO_EXTS for f in saved):
        zpath = dest_dir / "photos.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            for sp in saved:
                z.write(sp, sp.name)
        input_path, kind = zpath, "photos"
    else:
        shutil.rmtree(dest_dir, ignore_errors=True)
        return jsonify(error="Drop one video, or one or more photos / a zip of photos."), 400

    return jsonify(upload_id=upload_id, kind=kind, input_path=str(input_path),
                    filename=input_path.name, count=len(saved))


@app.route("/api/jobs", methods=["GET"])
def list_jobs():
    result, seen = [], set()
    with JOBS_LOCK:
        active = list(JOBS.values())
    for job in sorted(active, key=lambda j: j.started_at, reverse=True):
        result.append(job_snapshot(job))
        seen.add(job.id)
    if JOBS_DIR.is_dir():
        for d in sorted(JOBS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not d.is_dir() or d.name in seen:
                continue
            entry = {"id": d.name, "status": "unknown", "score": None, "badge": None}
            try:
                jj = json.loads((d / "reports" / "job.json").read_text())
                entry["status"] = jj.get("status")
            except (OSError, json.JSONDecodeError):
                pass
            try:
                qu = json.loads((d / "reports" / "quality_user.json").read_text())
                entry["score"], entry["badge"] = qu.get("score"), qu.get("badge")
            except (OSError, json.JSONDecodeError):
                pass
            result.append(entry)
    return jsonify(jobs=result)


@app.route("/api/jobs", methods=["POST"])
def create_job():
    data = request.get_json(force=True)
    upload_id = data.get("upload_id", "")
    tier = data.get("tier", "print")
    surface = data.get("surface", "auto")
    p = live_pipeline()
    profiles = {
        "dense_profile": data.get("dense_profile", p.DEFAULT_DENSE_PROFILE),
        "sam2_carve_profile": data.get("sam2_carve_profile", "off"),
        "base_cap": data.get("base_cap", "off"),
        "coverage_selection": data.get("coverage_selection", "off"),
    }
    name = (data.get("name") or "").strip()

    if tier not in p.TIERS:
        return jsonify(error=f"Unknown tier '{tier}'."), 400
    if surface not in ("auto", "smooth", "detailed"):
        return jsonify(error=f"Unknown surface mode '{surface}'."), 400
    if profiles["dense_profile"] not in p.DENSE_PROFILES:
        return jsonify(error=f"Unknown dense profile '{profiles['dense_profile']}'."), 400
    if profiles["sam2_carve_profile"] not in p.SAM2_CARVE_PROFILES:
        return jsonify(error=f"Unknown SAM2 carve profile '{profiles['sam2_carve_profile']}'."), 400
    if profiles["base_cap"] not in p.BASE_CAP_MODES:
        return jsonify(error=f"Unknown base cap mode '{profiles['base_cap']}'."), 400
    if profiles["coverage_selection"] not in p.COVERAGE_SELECTION_MODES:
        return jsonify(error=f"Unknown coverage selection mode '{profiles['coverage_selection']}'."), 400

    updir = (UPLOADS_DIR / upload_id).resolve()
    if not updir.is_dir():
        return jsonify(error="Upload not found — drop the file again."), 400
    input_path = Path(data.get("input_path", "")).resolve()
    if updir not in input_path.parents:
        return jsonify(error="Invalid input path."), 400

    job_id = slugify(name) or time.strftime("job-%Y%m%d-%H%M%S")
    with JOBS_LOCK:
        if job_id in JOBS and JOBS[job_id].status == "running":
            return jsonify(error=f"Job '{job_id}' is already running."), 409
        job = Job(job_id, tier, surface, input_path, profiles)
        JOBS[job_id] = job
    threading.Thread(target=run_job_process, args=(job,), daemon=True).start()
    return jsonify(id=job_id)


@app.route("/api/jobs/<job_id>")
def job_status(job_id):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        return jsonify(error="not found"), 404
    return jsonify(job_snapshot(job))


@app.route("/api/jobs/<job_id>/events")
def job_events(job_id):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        return jsonify(error="not found"), 404

    q = Queue()
    with job.lock:
        backlog = list(job.lines)
        job.subscribers.append(q)

    def gen():
        try:
            for line in backlog:
                yield f"data: {json.dumps({**job_snapshot(job), 'type': 'log', 'line': line})}\n\n"
            while True:
                try:
                    ev = q.get(timeout=1.0)
                except Empty:
                    ev = {"type": "tick"}
                if ev.get("type") != "end" and job.status != "running":
                    ev = {"type": "end"}
                payload = {**job_snapshot(job), **ev}
                yield f"data: {json.dumps(payload)}\n\n"
                if ev.get("type") == "end":
                    break
        finally:
            with job.lock:
                if q in job.subscribers:
                    job.subscribers.remove(q)

    return Response(gen(), mimetype="text/event-stream")


@app.route("/api/jobs/<job_id>/file/<path:relpath>")
def job_file(job_id, relpath):
    jdir = (JOBS_DIR / job_id).resolve()
    top = relpath.split("/", 1)[0]
    if top not in ALLOWED_SUBDIRS:
        abort(403)
    target = (jdir / relpath).resolve()
    if jdir != target and jdir not in target.parents:
        abort(403)
    if not target.is_file():
        abort(404)
    return send_file(target)


@app.route("/api/jobs/<job_id>/export", methods=["POST"])
def export_job(job_id):
    src = JOBS_DIR / job_id
    if not src.is_dir():
        return jsonify(error="Job not found."), 404
    dest = WIN_OUTPUTS_DIR / job_id
    dest.mkdir(parents=True, exist_ok=True)
    copied = []
    for sub in ALLOWED_SUBDIRS:
        s = src / sub
        if s.is_dir():
            shutil.copytree(s, dest / sub, dirs_exist_ok=True)
            copied.append(sub)
    return jsonify(ok=True, dest=str(dest), copied=copied)


@app.route("/api/jobs/<job_id>/open-folder", methods=["POST"])
def open_folder(job_id):
    dest = WIN_OUTPUTS_DIR / job_id
    if dest.is_dir():
        target = str(dest)
    else:
        target = f"\\\\wsl$\\{WSL_DISTRO}\\home\\{os.environ.get('USER', 'ben')}\\photo3d-pipeline\\jobs\\{job_id}"
    subprocess.Popen(["explorer.exe", target])
    return jsonify(ok=True)


if __name__ == "__main__":
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    app.run(host="127.0.0.1", port=5151, threaded=True)
