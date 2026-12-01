#!/usr/bin/env bash
# Dense cloud + mesh with OpenMVS, from a run_sfm.py model.
#
# usage: run_mvs.sh <sparse_model_dir> <photo_dir> <out_dir> [resolution_level]
#   e.g. run_mvs.sh results_full/loftr/sparse/0 foliage/Data results_full/mvs 2
#
# Writes <out_dir>/scene_dense.ply (dense cloud), scene_mesh.ply (full mesh) and
# web/web.obj (10% decimated mesh, for make_textured_viewer.py).
# resolution_level 2 = quarter-size depth maps (~20 min for 152 photos on an 8-core i9-9900K).
# Set OPENMVS_BIN if OpenMVS is not in the default location below.
set -euo pipefail
SPARSE="$1"; PHOTOS="$2"; OUT="$3"; L="${4:-2}"
B="${OPENMVS_BIN:-/c/Users/${USER:-$USERNAME}/AppData/Local/openMVS/v2.4.0/vc17/x64/Release}"
PY="${PYTHON:-python}"
[ -x "$B/DensifyPointCloud.exe" ] || [ -x "$B/DensifyPointCloud" ] || { echo "OpenMVS not found in $B (set OPENMVS_BIN)"; exit 1; }

step() { echo "=== $1  $(date +%T)"; shift; "$@"; }

step undistort "$PY" -c "import pycolmap, sys; pycolmap.undistort_images(sys.argv[1], sys.argv[2], sys.argv[3], output_type='COLMAP')" "$OUT" "$SPARSE" "$PHOTOS"
cd "$OUT"
step import    "$B/InterfaceCOLMAP"   -i . -o scene.mvs --image-folder images
step densify   "$B/DensifyPointCloud" scene.mvs -o scene_dense.mvs --resolution-level "$L"
# -d thins the dense points before meshing; the default (1.5 px) runs out of memory on 32 GB
# for the full 614-photo flight (19 M points). Override with MESH_MIN_DIST.
step mesh      "$B/ReconstructMesh"   scene_dense.mvs -o scene_mesh.mvs -d "${MESH_MIN_DIST:-4}"
# TextureMesh is only used here to decimate and export the mesh: its own texture atlas is
# scrambled on this kind of data, so make_textured_viewer.py drapes the orthophoto instead.
mkdir -p web
step decimate  "$B/TextureMesh"       scene_dense.mvs -m scene_mesh.ply -o web/web.mvs \
               --export-type obj --decimate 0.1 --resolution-level "$L" --max-texture-size 4096
echo "=== done  $(date +%T)"
