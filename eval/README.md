# eval/ — regression & A/B harness (2026-07-07 audit, Phase 0)

The §11 quality score saturates its geometry/texture dimensions on any decent
capture, so mesh-quality changes are invisible to it. This harness is what
makes the roadmap measurable: `mesh_metrics.py` records the per-stage numbers,
these tools compare them across runs with statistical honesty.

Everything runs **inside WSL** with the pipeline venv (GPU + colmap needed):

```bash
PY=~/photo3d-pipeline/.venv/bin/python
cd "/mnt/c/Users/Ben/Desktop/3d Model Pipeline Worker"
```

## Workflow

**Unattended Phase 2 batch while away:**

```bash
$PY eval/phase2_batch.py
```

Default behavior:

- product tiers only (`phoenix-print`, `sneaker-print`)
- pins any missing baseline first
- runs `fusion_strict`, `patchmatch_strict`, then `base_cap_auto`
- skips to the next job if one fails or times out
- writes easy inspection folders under `eval/results/phase2-*`, including key
  metric deltas, chamfer, quality JSON, logs, and turntable images when present

Use `--include-slow` only if you intentionally want to spend time on
`patchmatch_detail`.

**1. Characterize variance first (once per product reference/tier, ~20-45 min/run):**

```bash
$PY eval/eval_run.py --input IMG_1901.MOV --name phoenix-print --tier print -n 3
```

Writes `eval/variance-phoenix-print.json`: per-metric run-to-run spread +
pairwise inter-run chamfer between export meshes. Keep all N runs in one
invocation — WSL idle-suspends between separate `wsl.exe` calls
(WORKER-PORT-LOG.md gotcha).

**2. Pin baselines:**

```bash
$PY eval/eval_regression.py            # first run pins missing baselines automatically
```

**3. Gate every change:**

```bash
$PY eval/eval_regression.py            # exit 1 if any metric leaves tolerance
```

Tolerance per metric = 1.5× the observed spread from the variance envelope
(fallback: 10% relative when no envelope exists; score ±2; booleans exact).

**4. A/B a specific experiment:**

```bash
$PY eval/eval_compare.py ~/photo3d-pipeline/jobs/eval/phoenix-print-r0 \
    ~/photo3d-pipeline/jobs/eval/patchmatch-sweep-cfg3 \
    --envelope eval/variance-phoenix-print.json --chamfer
```

Deltas are flagged `SIGNIFICANT` only beyond 1.5× spread — a delta inside the
envelope is noise, not a win.

Phase 2 experiment runs are launched by passing one profile at a time, for example:

```bash
$PY eval/eval_run.py --input IMG_1901.MOV --name phoenix-print-fusion-strict \
    --tier print -n 1 --dense-profile fusion_strict
```

Available profile flags mirror `reconstruction_pipeline.py`: `--dense-profile`,
`--sam2-carve-profile`, `--base-cap`, and `--coverage-selection`. Defaults preserve
the current production path.

`preview` is only a fast smoke tier. Do not accept or reject product-quality
geometry changes from preview output; use `print` or `full` for Phase 2 gates.

Before testing `--base-cap auto`, verify the worker environment can import
`manifold3d`; otherwise the run will warn and fall back to the current repair path.

**5. Intentional improvements move the baseline explicitly:**

```bash
$PY eval/eval_regression.py --rebaseline --reason "PatchMatch profile v2 (2.1): fidelity +X outside envelope"
```

`--reason` is mandatory: baselines move on human sign-off, never to turn a red
run green.

## Notes

- `references.json` maps reference inputs to product-quality tiers. Confirm the assumed
  IMG_1901=phoenix / IMG_1929=sneaker mapping before first pin, and add a third
  object (different material/scale) before locking PatchMatch profiles.
- Chamfer aligns meshes first (canonical scale/center + PCA-seeded ICP) because
  COLMAP's gauge is arbitrary per run; treat sub-0.1‰ differences as alignment
  floor, not signal.
- Job dirs land under `~/photo3d-pipeline/jobs/eval/` — the future retention
  sweep (roadmap H5) must exclude them and the pinned reference jobs.
- `test_gates.py` remains the fast synthetic inner loop; this is the outer loop.
