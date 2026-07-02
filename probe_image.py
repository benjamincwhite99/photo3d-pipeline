"""One-off probe of the pipeline image: COLMAP version/flags + OpenMVS presence."""
import modal
from pipeline_modal import app, image

probe_image = image.add_local_python_source("pipeline_modal")


@app.function(image=probe_image, timeout=300)
def probe():
    import subprocess
    from pathlib import Path

    def run(cmd):
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        return r.stdout + r.stderr

    print("=== colmap version ===")
    print(run("colmap help | head -5"))
    print("=== OPENMVS_BUILD_FAILED marker:", Path("/opt/OPENMVS_BUILD_FAILED").exists())
    print("=== TextureMesh:", run("which TextureMesh InterfaceCOLMAP"))
    for cmd in ("feature_extractor", "sequential_matcher", "patch_match_stereo",
                "stereo_fusion", "model_analyzer", "bundle_adjuster"):
        out = run(f"colmap {cmd} --help")
        flags = [l.strip() for l in out.splitlines()
                 if "max_image_size" in l or "geom_consistency" in l
                 or "use_gpu" in l or "input_type" in l or "overlap" in l]
        print(f"=== {cmd}: {flags[:8]}")


@app.function(image=probe_image, timeout=300)
def probe_versions():
    """Dump exact versions in the cached image so pins encode the status quo."""
    import subprocess
    from importlib.metadata import version

    print("=== os-release ===")
    print(open("/etc/os-release").read())
    print("=== colmap ===")
    print(subprocess.run("colmap help", shell=True, capture_output=True,
                         text=True).stdout.splitlines()[:2])
    for repo in ("/opt/openmvs", "/opt/vcglib"):
        r = subprocess.run(f"git -C {repo} rev-parse HEAD", shell=True,
                           capture_output=True, text=True)
        print(f"=== {repo} HEAD: {r.stdout.strip() or r.stderr.strip()}")
    print("=== pip versions ===")
    for pkg in ("numpy", "opencv-python-headless", "pillow", "pillow-heif",
                "imagehash", "trimesh", "scipy", "networkx", "open3d",
                "rembg", "onnxruntime", "pycolmap", "pymeshfix"):
        try:
            print(f"{pkg}=={version(pkg)}")
        except Exception as e:
            print(f"{pkg}: {e}")
    print("=== pymeshfix API ===")
    import numpy as np
    import pymeshfix
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.1]], float)
    f = np.array([[0, 1, 2], [1, 3, 2]])
    mf = pymeshfix.MeshFix(v, f)
    mf.repair()
    for attr in ("v", "f", "points", "faces", "mesh"):
        print(f"  mf.{attr}: {'yes, shape=' + str(getattr(mf, attr).shape) if hasattr(mf, attr) and hasattr(getattr(mf, attr), 'shape') else hasattr(mf, attr)}")
