# Foliage SfM

Builds 3D models and orthophotos from DJI drone photos of dense tree canopy, using only
open-source tools. Plain COLMAP SIFT matching fails to tie canopy photos together, so the
pipeline uses learned matching (LoFTR) on GPS-neighbour pairs, fed into COLMAP with RTK
GPS priors, then OpenMVS for the dense model.

![Mesh with the orthophoto draped on it](docs/figures/textured_mesh.jpg)

| Sparse model (LoFTR + COLMAP, 152 photos) | Orthophoto, 3 cm (north is left) |
|---|---|
| ![](docs/figures/sparse_points.jpg) | ![](docs/figures/orthophoto_preview.jpg) |

## Pipeline

```
DJI photos ──► run_sfm.py ──► run_mvs.sh ──► make_ortho.py ──► make_textured_viewer.py
  (EXIF/XMP     LoFTR matches    OpenMVS dense     true orthophoto     browser 3D viewer
   GPS + pose)  + COLMAP SfM     cloud + mesh      (GeoJPEG, UTM)      (mesh + orthophoto)
```

| step | what it does | packages |
|---|---|---|
| metadata | GPS, altitude and gimbal pose from DJI EXIF/XMP | Pillow, NumPy |
| matching | LoFTR on pairs within `--pair-dist` m; each pair rotated upright from the flight yaw | PyTorch, Kornia, OpenCV |
| SfM | keypoints snapped to a grid so tracks form, then COLMAP verification and incremental mapping with GPS priors | pycolmap |
| dense + mesh | undistort, depth maps, fused cloud, Delaunay mesh | pycolmap, OpenMVS |
| orthophoto | DSM from the dense cloud, each pixel coloured from the nearest camera with feathered seams, world file + `.prj` | NumPy, OpenCV, pyproj |
| viewers | standalone HTML pages (data embedded, open from disk) | three.js (loaded from unpkg), trimesh |

## Setup

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements-gpu.txt    # Windows; use .venv/bin/ on Linux/macOS
```

`requirements-gpu.txt` adds PyTorch and Kornia for LoFTR. Without an NVIDIA GPU it runs on
CPU (about 70 min of matching for 152 × 20 MP photos on an 8-core i9-9900K). With one, install
the CUDA build of PyTorch first; the code picks it up automatically.

For the dense stage, download the [OpenMVS](https://github.com/cdcseacave/openMVS/releases)
binaries (tested with v2.4.0, Windows) and set `OPENMVS_BIN` to the folder holding
`DensifyPointCloud`.

## Run

Put the photos in one folder (`foliage/Data/` is ignored by git), then:

```bash
# 1. sparse model: LoFTR matches + COLMAP, constrained to RTK GPS (σ = 5 cm)
python run_sfm.py --images foliage/Data --methods loftr --pair-dist 20 --grid 8 \
    --gps-prior-std 0.05 --out results_full

# 2. dense cloud + mesh (resolution level 2 = quarter-size depth maps)
bash run_mvs.sh results_full/loftr/sparse/0 foliage/Data results_full/mvs 2

# 3. orthophoto: orthophoto.jpg + .jgw + .prj, opens georeferenced in QGIS/ArcGIS
python make_ortho.py results_full/mvs results_full/mvs/scene_dense.ply \
    results_full/ortho/orthophoto --gsd 0.03 --gps-images foliage/Data

# 4. viewers (double-click the .html files)
# all stages in one page: cameras, sparse, dense, surface, textured, flat map (keys 1-6)
python make_stages_viewer.py --sparse results_full/loftr/sparse/0 \
    --dense results_full/mvs/scene_dense.ply --mesh results_full/mvs/web/web.obj \
    --ortho results_full/ortho/orthophoto.jpg --out results_full/viewer_stages.html
# or one stage per page
python make_viewer.py results_full/loftr/sparse/0 results_full/viewer_sparse.html
python make_viewer.py results_full/loftr/sparse/0 results_full/viewer_dense.html \
    results_full/mvs/scene_dense.ply
python make_textured_viewer.py results_full/mvs/web/web.obj \
    results_full/ortho/orthophoto.jpg results_full/mvs/sparse results_full/viewer_textured.html
```

`run_sfm.py` checkpoints matches, so an interrupted run picks up where it stopped.
`--methods sift,loftr,lightglue` compares COLMAP's own SIFT against the learned matchers.

## Results (DJI Mavic 3T, RTK, nadir)

| | photos registered | 3D points | reprojection error | camera vs RTK GPS (RMSE) |
|---|---|---|---|---|
| COLMAP SIFT, exhaustive (42-photo subset) | 15 of 42, split into 2 models | 513 | 1.15 px | 1.04 m |
| LoFTR, no GPS prior (42) | 42 of 42 | 24,000 | 1.28 px | 10.6 m (domed) |
| LoFTR + GPS prior (42) | 42 of 42 | 24,100 | 1.32 px | 0.52 m |
| LoFTR + GPS prior (first 152) | 152 of 152 | 323,600 | 1.36 px | 0.77 m |
| **LoFTR + GPS prior (full flight, 614)** | **614 of 614** | **2,010,671** | **1.37 px** | **0.74 m** |

For the 152-photo section OpenMVS gives 4.2 M dense points and a 104 × 453 m orthophoto at 3 cm.
For the full 614-photo flight it gives 18.9 M dense points and a 241 × 434 m orthophoto at 3 cm.
The full flight took about 9 h on the i9-9900K CPU: 5.5 h matching, 1.8 h mapping, and about
1.5 h for the dense cloud, mesh and orthophoto.

- SIFT cannot connect the canopy: it registers a third of the photos, in separate pieces.
- Without GPS, nadir-only strips bend into a dome (±20 m). A GPS prior removes it. Because
  the prior uses the same GPS the error is measured against, the RMSE is no longer an
  independent accuracy check.
- OpenMVS `TextureMesh` produces scrambled texture atlases on this data, so the textured
  viewer drapes the orthophoto on the mesh from above. Tops look right; steep sides are stretched.
- Crown edges in the orthophoto smear where the DSM is noisy. Densifying at resolution
  level 1 should help.

## Matching experiments

`run_experiment.py` is the original benchmark that chose LoFTR. It compares matchers on a
synthetic canopy with exact ground truth, or on real photo pairs.

```bash
python run_experiment.py --methods sift,loftr,consensus_loftr,lightglue
python run_experiment.py --images foliage/Data --canopy-height 20 --methods sift,blobs,loftr
```

| method (synthetic, dense canopy, 1.5 px wind) | correct inliers/pair | coverage | precision |
|---|---|---|---|
| SIFT | 16.5 | 14% | 84% |
| binary blobs | 1.8 | 21% | 11% |
| LightGlue | 228 | 57% | 43% |
| LoFTR | 789 | 70% | 66% |

![SIFT vs LoFTR matches on the same synthetic canopy pair](docs/figures/matches_loftr.jpg)

Other methods: `blobs` (vegetation-index crown/gap shapes), `mser`, and `consensus_*`
(only use pixels that neighbouring photos agree on). Raw numbers: `docs/figures/results.csv`.

## Layout

| file | |
|---|---|
| `run_sfm.py` | matching + COLMAP reconstruction, scored against GPS |
| `run_mvs.sh` | OpenMVS dense cloud, mesh, decimated web mesh |
| `make_ortho.py` | true orthophoto + world file |
| `make_viewer.py` | point-cloud viewer (sparse or dense) |
| `make_textured_viewer.py` | mesh + draped orthophoto viewer |
| `make_stages_viewer.py` | one viewer that steps through every stage |
| `run_experiment.py` | matcher benchmark (synthetic or real pairs) |
| `foliage/dji_meta.py` | DJI XMP/EXIF pose, incl. the nadir yaw/roll gimbal-lock fix |
| `foliage/sfm.py` | GPS pairing, upright rotation, keypoint merging, COLMAP database |
| `foliage/matchers.py` | SIFT, LoFTR, LightGlue, mask and pose-prior filters |
| `foliage/mvs_io.py` | OpenMVS dense PLY reader |
| `foliage/vegetation.py`, `blobs.py`, `consensus.py`, `verify.py`, `synthetic.py`, `device.py` | benchmark pieces |
