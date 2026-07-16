# Pipeline GUI

A local control panel for `reconstruction_pipeline.py`: drag in a video/photos,
pick tier + surface mode, watch live logs and a progress bar, get the score
and turntable render when it's done. Never touches the algorithm — it just
shells out to the exact same CLI documented in
[`WORKER-SETUP.md`](../docs/operations/WORKER-SETUP.md), always
against this repo's own current copy of the file (see below), so algorithm
changes you make here take effect on the next run automatically.

## Launch

Double-click **`Launch Pipeline GUI.bat`** in the repo root. It starts the
server inside WSL (if not already running), starts the ngrok tunnel for the
public fotoscraft.com worker proxy (if ngrok is available), and opens it in
an app-style Edge window (`--app=`, no tabs/address bar).

Defaults: WSL distro `Ubuntu-24.04`, local port `5151`, ngrok domain
`satiable-stagnate-unissued.ngrok-free.dev`. Override with
`PHOTO3D_WSL_DISTRO`, `PHOTO3D_GUI_PORT`, `PHOTO3D_NGROK_DOMAIN`, or
`NGROK_EXE` if this machine changes.

## How it's wired

- `server.py` runs *inside* WSL (Ubuntu-24.04), using its own tiny venv at
  `~/.venvs/photo3d-gui` (Flask only — kept separate from the pipeline's own
  `.venv` so this never risks that install). WSL2 forwards `127.0.0.1:5151`
  to Windows automatically, so the Edge window on the Windows side just talks
  to `http://127.0.0.1:5151/`.
- Uploaded files land in `~/photo3d-pipeline/gui_uploads/<id>/` inside WSL,
  then get passed straight to `python <this repo>/reconstruction_pipeline.py
  --input ... --job-dir jobs/<job_id> --tier ... --surface ...`
  (`subprocess.Popen`, same invocation as the docs) using the pipeline's real
  `.venv` (colmap/openmvs/torch/etc) but **this repo's own copy of the script**
  (`Path(__file__).parent.parent / "reconstruction_pipeline.py"`), not the
  separate `~/photo3d-pipeline` checkout. Every job run reads the file fresh
  off disk — edit the algorithm here, hit "Start reconstruction" again, and
  the very next run uses your change. No copy/sync/restart step, and nothing
  to keep in sync with the WSL-side clone.
- Stdout is parsed for the `[ XX.X%] Stage — Label ...` / `done in Ns` lines
  the pipeline already prints (see `PROGRESS`/`USER_LABELS` in
  `reconstruction_pipeline.py`) and streamed to the browser over SSE for the
  live terminal + progress bar. ETA is a simple linear projection from elapsed
  time and current percent — there's no per-stage timing model.
- `TIERS` and the video/photo extension sets are imported directly from
  this repo's `reconstruction_pipeline.py` (read-only) and `importlib.reload`ed
  on every request that needs them (`live_pipeline()` in `server.py`), so the
  tier dropdown and upload validation reflect the current file even without
  restarting the server — verified by adding a throwaway tier, confirming
  `/api/config` picked it up with zero restart, then reverting it.
- "Open job folder" / "Copy to outputs/" read straight from the job's real
  directory in WSL (`~/photo3d-pipeline/jobs/<id>/`); "Copy to outputs/" copies
  the deliverable subdirs (`preview/ exports/ reports/ metadata/ logs/`) to
  this repo's own `outputs/<id>/`, matching the layout already used for
  `phoenix01` etc.
- Job history (the left-hand list) is a merge of in-memory active jobs and
  whatever's already sitting in `~/photo3d-pipeline/jobs/` on disk.

## One-time setup already done on this machine

- `sudo apt install python3.12-venv` (needed for any venv/pip to work at all).
- `python3 -m venv ~/.venvs/photo3d-gui && pip install flask numpy` (numpy
  only because `reconstruction_pipeline.py` imports it at module level, and
  the GUI imports that module for `TIERS`/extensions — see above).

## Notes

- Input files currently accepted: one video, one photo zip, or a set of
  loose photo files (auto-zipped server-side) — matches what the pipeline's
  local `raw/` intake actually supports today (folders aren't accepted by the
  CLI directly; zip them first, which the GUI does for you).
- Reusing a job name resumes that job from its last completed stage (the
  pipeline's own manifest-based resume) — nothing GUI-specific.
- The GUI only targets the local WSL worker, not the Modal path
  (`pipeline_modal.py`).
