# Session notes — 2026-07-06

## What this session was about

Wiring the video/COLMAP reconstruction worker (this repo) into the live
site, fotoscraft.com (repo: `benjamincwhite99/printbridge`), so a real user
can drag and drop a video in and get a 3D model back — plus fixing a real
production incident and a real UX gap discovered along the way.

## 1. Wired the worker into fotoscraft.com via ngrok + an authenticated proxy

The site is public; the worker (`gui/server.py`) only ever expected to be
hit from `127.0.0.1`. Rather than exposing it directly:

- **`gui/server.py`**: added a shared-secret gate (`WORKER_API_KEY` env var,
  `X-Worker-Key` header, checked in a `@app.before_request` hook on every
  `/api/*` route) and a `MAX_CONTENT_LENGTH` cap, so it's safe to expose
  publicly without becoming free/open compute for anyone who finds the URL.
- **ngrok**: reserved a static free-tier domain
  (`satiable-stagnate-unissued.ngrok-free.dev`) so the tunnel URL doesn't
  change on every restart.
- **New Supabase Edge Function `video-worker-proxy`**: the browser never
  talks to ngrok directly. This function requires a valid Supabase session
  (same auth pattern as `create-checkout-session`), holds the real
  `WORKER_BASE_URL`/`WORKER_API_KEY` secrets server-side, and proxies
  upload/start/status/file requests through to the worker.
- **`create.html` / `app.js`**: added a third "Video" mode alongside the
  existing photo/model modes, with a tier selector (preview/full/print) and
  its own worker panel.

Verified end-to-end at the time: auth-gated proxy round-trips correctly,
worker rejects any request without the right key, and a real video
submitted from the live site produced a real finished model.

## 2. Fixed a live production outage (unrelated to the video feature, but caused by pushing it)

Pushing the Video-mode commit triggered Vercel's normal git-integrated
auto-deploy, which rebuilt the site purely from the GitHub repo — and
`site/config.js` (the Supabase anon key + Stripe publishable key) had
**never actually been committed**, only ever deployed via a manual
`vercel --prod` from the Mac. The rebuild shipped without it, breaking
Supabase login for the entire site, not just the new feature.

Fix: committed the real `site/config.js` (its contents — anon key, Stripe
publishable key — are meant to be public/browser-visible) and rewrote
`.gitignore` to stop excluding it, with a comment explaining why and warning
never to do this for an actual secret/service-role key. Verified live
(`curl fotoscraft.com/config.js` returned the committed content).

## 3. Found and fixed the "job finishes, nobody finds out" gap

A submitted video job actually finished in 22 minutes with a 91/100
"Excellent" score — but sat completed for over an hour with the site still
showing "processing," because the original design polled job status from a
plain in-page loop (`app.js`) with no persistence. Closing the tab, letting
it sleep, or reloading silently killed the poll loop with no way to recover.

Real fix — moved tracking server-side, redesigned so nobody has to wait on
a page at all:

- **New `video_jobs` Supabase table** (RLS: users see only their own rows).
- **`video-worker-proxy`** now inserts a row when a job starts.
- **New Edge Function `video-job-poller`**, invoked every minute by
  Supabase Cron (pg_cron + pg_net, migration `supabase-migration-005.sql`):
  checks all `running` jobs directly against the worker, updates
  progress, and on completion uploads `model.glb` / `model.stl` /
  `turntable.png` to the existing `job-files` Storage bucket, updates the
  row, and **emails the user via Resend** (reusing the existing
  `stripe-webhook`/`notify-bid-*` email pattern — no new email
  infrastructure needed). Jobs stuck unreachable for 3+ hours get marked
  `stalled` with their own email instead of polling forever.
- **`app.js`**: the video flow is now fire-and-forget — start the job, show
  "we'll email you," done. A new `?videoJob=<id>` handler lets `create.html`
  load an already-finished job's stored model straight from Storage (no
  worker/tunnel dependency at that point) and re-enter the normal checkout
  flow.
- **`dashboard.html` / `dashboard.js`**: new "My Video Jobs" tab showing
  status/progress, with a "View model →" link once ready.

Deployed and verified: table + RLS live, both Edge Functions deployed,
`POLLER_SECRET` set, cron confirmed firing via a manual poller invocation
against the real DB, and the new dashboard tab confirmed live on
fotoscraft.com.

## 4. Fixed a real progress-reporting gap in the pipeline itself

While checking on a real job, noticed `RunDenseReconstruction` (COLMAP
`patch_match_stereo`, the single most GPU-intensive stage, often 10-20+
minutes) always reported a flat 0% — it runs as one long subprocess with no
progress output in the pipeline's own `[pct%]` log format, so both the
local GUI and the new site dashboard just showed 0% for its whole duration.

Fix (`reconstruction_pipeline.py`): COLMAP already prints
`Processing view N / M` per-view to its own stdout, which was being
redirected straight to a log file and never surfaced. Added
`sh_dense_progress()`, used only for the `patch_match_stereo` call, which
tails that output and emits the same `[pct%] stage — label ...` format the
existing log parser (`gui/server.py`) already understands — so this stage
now shows real incremental progress instead of sitting at 0%. Synced into
the WSL-native repo copy the worker actually runs from
(`~/photo3d-pipeline`), committed, and pushed
(`photo3d-pipeline@a8115ad..baa21be`). Only affects jobs started after the
fix — the job running at the time keeps its own already-loaded code.

## 5. Machine restart silently dropped the tunnel, orphaning a real job

Checked on a job the user thought was still running — it wasn't. The
machine (or WSL) had restarted at some point; `gui/server.py` came back up
fine, but the ngrok tunnel didn't, and the job's own subprocess was killed
mid-flight in the process. Its files showed it had actually gotten
further than expected — dense reconstruction, meshing, texturing, and even
the final preview GLB (`preview/model.glb`, `turntable.png`) all completed
— before dying with no `reports/job.json` and no `exports/`, so it's stuck
showing "running" with no way to recover; it has to be resubmitted.

Separately, once the tunnel was manually restarted, the site still reported
"worker unreachable" for a *new* submission too, confirming the tunnel
(not just the one orphaned job) was actually down.

Fix — found that `Launch Pipeline GUI.ps1` already had (uncommitted, from
earlier work) logic to launch ngrok alongside the worker, but it had two
real bugs that would have kept it from ever working on this machine:
it looked for a Windows-native `ngrok.exe` (ngrok is only installed inside
WSL here) and used `--domain=`, a flag this ngrok version no longer accepts
(`--url=` only). Rewired the WSL-launch path to `exec` a dedicated
`run_ngrok_tunnel.sh` in a minimized window — the same pattern already used
for the worker itself (`run_photo3d_gui.sh`) — since passing a raw
`nohup ... & disown` shell string through `Start-Process`'s argument list
didn't reliably survive as a detached background process. Tested cold
(stopped ngrok, reran the launcher, confirmed the tunnel came back and
round-tripped correctly with the worker key). Committed
(`68bf4ab`) and pushed.

## Current state

- `gui/server.py` and the ngrok tunnel need to be running on this machine
  for any video job to actually process — this hasn't changed, but one
  double-click of `Launch Pipeline GUI.bat` now reliably brings up both.
- Video jobs are now tracked independently of the browser: submit, close
  the tab, get an email, view the result later from
  fotoscraft.com/dashboard.html under "My Video Jobs."
- Dense reconstruction progress will show real percentages starting with
  the next job submitted (not the one that was already running today).
- One job from today (`job-20260706-225045`) is permanently stuck as
  "running" in the dashboard — it was killed by the same restart that
  dropped the tunnel, got most of the way through, but never finalized.
  It needs to be resubmitted; nothing will resolve it automatically.

## Not done / worth a look next

- `video-job-poller` doesn't handle the worker returning a definitive dead
  status for a job it no longer recognizes ("unknown" from
  `gui/server.py`'s disk-fallback listing) — right now that just gets
  silently skipped each poll, so a job like the one above stays "running"
  forever in Supabase instead of eventually being marked `failed`/`stalled`
  with its own email. The existing 3-hour "unreachable" stale check only
  covers the tunnel/worker being unreachable, not the worker being up but
  having forgotten the job.
- The WSL-native `~/photo3d-pipeline` git clone is significantly behind its
  own committed history (large uncommitted working-tree drift found while
  syncing today's fix) — worth reconciling at some point so that repo isn't
  silently diverging from GitHub.
