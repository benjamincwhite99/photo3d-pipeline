# Phoenix Stage 2 grain-source and CUMVS ablations

Promoted from local run `stage2-phoenix-fresh-hybrid-v1` so the evidence migrates without the 22 GB `jobs-ai/` tree. All values are record-only. The low-frequency envelope, DA3 observations, cameras, held-outs, scale, orientation, SDF resolution, and triangle ceiling were frozen across runs.

| Run | CUMVS samples | Triangles | Mean IoU | Delta IoU | Boundary px | Changed vertices | Outside 4-voxel feather | Witnesses outside feather |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 0 | 243734 | 0.773161 | +0.000000 | 4.0957 | - | - | - |
| all | 24398 | 251182 | 0.776513 | +0.003351 | 3.9687 | - | - | - |
| all_local_2v | 1063 | 243910 | 0.773812 | +0.000650 | 4.0858 | 0.555% | 2.511% | 0.000% |
| patch_0000_cumvs | 1187 | 244230 | 0.773269 | +0.000108 | 4.0916 | 0.784% | 100.000% | 100.000% |
| patch_0001_cumvs | 194 | 244054 | 0.774233 | +0.001072 | 4.0767 | 0.528% | 89.752% | 90.206% |
| patch_0002_cumvs | 5729 | 247536 | 0.772234 | -0.000927 | 4.0285 | 2.688% | 93.293% | 96.998% |
| patch_0003_cumvs | 4220 | 244996 | 0.775448 | +0.002287 | 4.0568 | 2.348% | 82.330% | 75.474% |
| patch_0004_cumvs | 1047 | 244780 | 0.774588 | +0.001427 | 4.0678 | 1.225% | 100.000% | 100.000% |
| patch_0005_cumvs | 8559 | 247830 | 0.772400 | -0.000761 | 4.0293 | 3.364% | 96.927% | 92.020% |
| patch_0006_cumvs | 2775 | 244182 | 0.775014 | +0.001853 | 4.0706 | 1.518% | 86.131% | 91.892% |
| patch_0007_cumvs | 687 | 244042 | 0.774063 | +0.000902 | 4.0804 | 0.551% | 100.000% | 99.854% |

## Result

Visible stair-stepping first appears when the aligned VGGT envelope is converted through the uniform 256 authoritative SDF. CUMVS is not the primary grain source. The one-patch runs also fail spatial locality: accepted witness points and resulting vertex changes extend beyond a four-voxel patch feather.

The two-voxel point gate rejects five off-support patches, retains 1,063 local samples from three patches, and keeps 97.5% of changed vertices inside the declared four-voxel output feather. Its mean IoU gain is only `+0.000650`, so it is a safety fix, not a solution to the dominant uniform-SDF stair-stepping.
