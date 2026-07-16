# Worker Setup — RTX 5070 Ti box

> This document covers the original COLMAP/OpenMVS worker bootstrap. Stage 2's
> additional DA3, CUDA OpenCV 4.13, and CUMVS paths are recorded in
> [`STAGE2-RUNBOOK.md`](../../colmap-trellis/docs/stage2/STAGE2-RUNBOOK.md).

Bootstrap for running the pipeline locally on the 5070 Ti PC (the spec's original
§14 target). No Modal involved: `reconstruction_pipeline.py` runs directly and
writes the same §12 job layout to a local folder.

Assumes **Ubuntu 24.04** — native or WSL2 — with the NVIDIA driver installed
(≥570 for Blackwell). On WSL2 the driver lives on the Windows side; everything
below happens inside the distro.

## 1. Clone

```bash
git clone https://github.com/benjamincwhite99/photo3d-pipeline.git
cd photo3d-pipeline
```

## 2. System packages

```bash
sudo apt update && sudo apt install -y ffmpeg git cmake build-essential zip wget \
  libboost-all-dev libnanoflann-dev libtinyxml2-dev libeigen3-dev libopencv-dev \
  libcgal-dev libpng-dev libjpeg-dev libtiff-dev libglu1-mesa-dev
```

## 3. CUDA toolkit 12.8+

The 5070 Ti is sm_120 (Blackwell) — the spec's §0 "build tax": distro/conda
COLMAP binaries won't have kernels for it, so you need CUDA ≥12.8 and a source
build. Install the toolkit from NVIDIA's apt repo (pick the 24.04 x86_64
instructions at https://developer.nvidia.com/cuda-downloads), then check:

```bash
nvcc --version   # must say 12.8 or newer
nvidia-smi       # must show the 5070 Ti
```

## 4. COLMAP (source build, sm_120)

```bash
git clone https://github.com/colmap/colmap.git /tmp/colmap && cd /tmp/colmap
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j$(nproc) && sudo cmake --install build
colmap help | head -2   # expect COLMAP 4.x with CUDA
```

Budget ~half a day for this step going wrong once (spec §0). If the mainline
build fights you, `-DCMAKE_CUDA_ARCHITECTURES=120-real` or a release tag ≥4.1
are the usual fixes.

## 5. OpenMVS (TextureMesh only — pinned recipe)

Same recipe the Modal image uses, including the pinned commits — see
`OPENMVS_BUILD` in `pipeline_modal.py`, which is the tested source of truth.
Condensed:

```bash
# CGAL 6 headers (24.04 ships 5.6)
wget -q https://github.com/CGAL/cgal/releases/download/v6.0.1/CGAL-6.0.1.tar.xz -O /tmp/cgal.tar.xz
sudo tar -xf /tmp/cgal.tar.xz -C /opt
cmake -S /opt/CGAL-6.0.1 -B /opt/CGAL-6.0.1/build && sudo cmake --install /opt/CGAL-6.0.1/build

sudo git clone https://github.com/cdcseacave/VCG.git /opt/vcglib
sudo git -C /opt/vcglib checkout 658ba36d0a5666650da6e066b4794efc5a463407

sudo git clone --recursive https://github.com/cdcseacave/openMVS.git /opt/openmvs
sudo git -C /opt/openmvs checkout 4694dedd9cc09852b6194bf425c45c5a91d4ba1c
sudo git -C /opt/openmvs submodule update --init --recursive
# drop the SFM module + apps we don't need; fix the OpenCV 4.6 constant
sudo sed -i '/ADD_SUBDIRECTORY(SFM)/d' /opt/openmvs/libs/CMakeLists.txt
sudo sed -i '/CreateStructure/d;/ExtractKeyframes/d' /opt/openmvs/apps/CMakeLists.txt
sudo sed -i 's/IMWRITE_JPEGXL_QUALITY/IMWRITE_JPEG_QUALITY/' /opt/openmvs/libs/Common/Types.inl

cmake -S /opt/openmvs -B /opt/openmvs/build -DCMAKE_BUILD_TYPE=Release \
  -DVCG_ROOT=/opt/vcglib -DCGAL_DIR=/usr/local/lib/cmake/CGAL \
  -DOpenMVS_USE_CUDA=OFF -DOpenMVS_BUILD_VIEWER=OFF \
  -DOpenMVS_USE_PYTHON=OFF -DOpenMVS_ENABLE_TESTS=OFF
cmake --build /opt/openmvs/build -j$(nproc)

# TextureMesh + InterfaceCOLMAP must be on PATH (the pipeline probes for them):
echo 'export PATH=/opt/openmvs/build/bin:$PATH' >> ~/.bashrc && source ~/.bashrc
```

If this build fails, the pipeline still runs — texturing degrades to vertex
colors with a warning (that's the ~64 vs 91 quality gap on the phoenix, so do
come back and fix it).

## 6. Python

```bash
sudo apt install -y python3.11 python3.11-venv   # open3d 0.18 needs ≤3.11
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-worker.txt
python -c "from rembg import new_session; new_session('u2net')"   # pre-download weights (~170MB)
```

`requirements-worker.txt` includes torch/torchvision/SAM2 for mask refinement
(§8 background removal) — pip can't resolve the `+cu132` local version alone,
so install those three lines with the extra index explicitly:

```bash
pip install torch==2.12.1+cu132 torchvision==0.27.1+cu132 \
  --index-url https://download.pytorch.org/whl/cu132
pip install git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4
mkdir -p checkpoints && wget -P checkpoints \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
```

This is optional — `GenerateMasks` falls back to rembg alone if torch/SAM2/the
checkpoint aren't present or CUDA isn't available, same graceful-degradation
pattern as the OpenMVS→vertex-color fallback. Use whatever `cuXXX` wheel index
matches your installed CUDA toolkit if it's not 13.2 (`pip index versions
torch` won't show local +cu tags; check https://download.pytorch.org/whl/torch/
for what's available).

## 7. Run + verify

```bash
python test_gates.py                 # free sanity check, no GPU: expect 8x ok

python reconstruction_pipeline.py --input ~/some_video.mp4 \
  --job-dir jobs/test01 --tier preview
# deliverables: jobs/test01/preview/model.glb, exports/, reports/quality.json
# texture proof: jobs/test01/preview/turntable.png  (trust this, not Quick Look)

python render_glb.py jobs/test01/preview/model.glb   # render any GLB/OBJ to PNG
```

`reports/quality.json → environment` records the exact library/COLMAP versions
of every run — attach it to any bug report or regression bisect.

## Notes

- The Modal path (`modal run pipeline_modal.py …`) keeps working unchanged from
  any machine with `pip install modal` — the worker and the cloud share this repo.
- Dense (PatchMatch) is the wall-clock hog (~34 min/100 frames on an L4-class
  GPU); the 5070 Ti should be in the same ballpark or better.
- Keep `requirements-worker.txt` in sync with the pins in `pipeline_modal.py`
  when either changes.
