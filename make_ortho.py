"""True orthophoto from an OpenMVS dense cloud + undistorted COLMAP images.

usage: python make_ortho.py <mvs_dir> <dense.ply> <out_prefix> [--gsd 0.03] [--gps-images foliage/Data]

<mvs_dir> is the COLMAP undistort folder used for OpenMVS (sparse/ + images/). Original photos
(--gps-images) are only read for their GPS tags, which undistortion strips.

1. DSM: max height of dense points per cell (coarse), holes filled, smoothed, upsampled.
2. Colour: each ortho pixel's 3D surface point is projected into the photo whose camera
   centre is nearest in XY (least relief displacement), sampled bilinearly.
3. Georeference: camera centres (model frame) are fitted to their EXIF GPS (UTM) with a
   similarity transform, and a world file + .prj are written next to the JPEG.
"""
import argparse
import json
import math
import os

import cv2
import numpy as np
import pycolmap
import pyproj

from foliage import dji_meta
from foliage.mvs_io import read_openmvs_ply

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
ap.add_argument("mvs_dir")
ap.add_argument("dense_ply")
ap.add_argument("out_prefix", help="e.g. results/ortho/orthophoto (writes .jpg/.jgw/.prj)")
ap.add_argument("--gsd", type=float, default=0.03, help="output pixel size (m)")
ap.add_argument("--gps-images", default="foliage/Data", help="original photos (for GPS tags)")
args = ap.parse_args()
mvs_dir, ply, out, gsd = args.mvs_dir, args.dense_ply, args.out_prefix, args.gsd
photo_dir = os.path.join(mvs_dir, "images")
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
DSM_CELL = 0.20
DSM_SMOOTH = 0.3  # Gaussian sigma (m) applied to the DSM
BLEND = 2.0  # seam feathering band (m) between the two nearest photos

rec = pycolmap.Reconstruction(os.path.join(mvs_dir, "sparse"))
cam = list(rec.cameras.values())[0]
fx, fy, cx, cy = cam.params
K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
imgs = [im for im in rec.images.values() if im.has_pose]
pose = lambda im: np.array((im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world).matrix())
centres = np.array([im.projection_center() for im in imgs])

# --- 1. DSM -------------------------------------------------------------------------
P, _ = read_openmvs_ply(ply)
lo, hi = np.percentile(P, 0.2, axis=0), np.percentile(P, 99.8, axis=0)
P = P[np.all((P >= lo) & (P <= hi), axis=1)]
x0, y0 = P[:, 0].min(), P[:, 1].min()
x1, y1 = P[:, 0].max(), P[:, 1].max()
W, H = int((x1 - x0) / DSM_CELL) + 1, int((y1 - y0) / DSM_CELL) + 1
ix = ((P[:, 0] - x0) / DSM_CELL).astype(int)
iy = ((y1 - P[:, 1]) / DSM_CELL).astype(int)  # row 0 = north
dsm = np.full(H * W, -np.inf, np.float32)
np.maximum.at(dsm, iy * W + ix, P[:, 2].astype(np.float32))
dsm = dsm.reshape(H, W)
valid = np.isfinite(dsm)
# coverage = area with data, gaps up to ~12 m bridged and interior holes filled
# (textureless roofs / ground give no dense points but are still seen by the photos)
cover = cv2.morphologyEx(valid.astype(np.uint8), cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61)))
ff = np.pad(cover, 1).copy()
cv2.floodFill(ff, None, (0, 0), 2)  # mark everything reachable from outside
cover = ff[1:-1, 1:-1] != 2
z = np.where(valid, dsm, 0).astype(np.float32)
while (~valid & cover).any():  # fill holes by averaging known neighbours inward
    zs = cv2.blur(np.where(valid, z, 0).astype(np.float32), (3, 3))
    ws = cv2.blur(valid.astype(np.float32), (3, 3))
    newly = ~valid & (ws > 0)
    if not newly.any():
        break
    z[newly], valid = zs[newly] / ws[newly], valid | newly
z = cv2.medianBlur(z, 5)
# smooth the DSM: per-cell canopy noise otherwise smears/swirls the projected texture
z = cv2.GaussianBlur(z, (0, 0), DSM_SMOOTH / DSM_CELL)
print(f"DSM {W}x{H} @ {DSM_CELL} m, coverage {cover.mean():.0%}")

# --- 2. colour ------------------------------------------------------------------------
OW, OH = int((x1 - x0) / gsd), int((y1 - y0) / gsd)
zf = cv2.resize(z, (OW, OH), interpolation=cv2.INTER_LINEAR)
mask = cv2.resize(cover.astype(np.uint8), (OW, OH), interpolation=cv2.INTER_NEAREST) > 0
# nearest camera (XY) on a 0.5 m grid, upsampled
CG = 0.5
gw, gh = int((x1 - x0) / CG) + 1, int((y1 - y0) / CG) + 1
gx, gy = np.meshgrid(x0 + (np.arange(gw) + 0.5) * CG, y1 - (np.arange(gh) + 0.5) * CG)
dist = np.sqrt((gx[..., None] - centres[:, 0]) ** 2 + (gy[..., None] - centres[:, 1]) ** 2).astype(np.float32)
order = np.argpartition(dist, 1, axis=-1)[..., :2]  # the two nearest cameras, either order
d2 = np.take_along_axis(dist, order, -1)
del dist
swap = d2[..., 0] > d2[..., 1]
order[swap], d2[swap] = order[swap][:, ::-1], d2[swap][:, ::-1]
d_1, d_2 = d2.transpose(2, 0, 1)
# weight of the nearest photo: 1 far from the seam, 0.5 on it (linear across BLEND metres)
w_1 = np.clip(0.5 + (d_2 - d_1) / (2 * BLEND), 0.5, 1.0).astype(np.float32)
up = lambda a, interp: cv2.resize(a.astype(np.float32), (OW, OH), interpolation=interp)
owners = [up(order[..., 0], cv2.INTER_NEAREST).astype(np.int32),
          up(order[..., 1], cv2.INTER_NEAREST).astype(np.int32)]
w_1 = up(w_1, cv2.INTER_LINEAR)
acc = np.zeros((OH, OW, 3), np.float32)
wsum = np.zeros((OH, OW), np.float32)
cols = x0 + (np.arange(OW) + 0.5) * gsd
rows = y1 - (np.arange(OH) + 0.5) * gsd
for k, im in enumerate(imgs):
    first = (owners[0] == k) & mask
    second = (owners[1] == k) & mask & (w_1 < 1)
    sel = np.nonzero(first | second)
    if not len(sel[0]):
        continue
    wk = np.where(first[sel], w_1[sel], 1 - w_1[sel])
    X = np.stack([cols[sel[1]], rows[sel[0]], zf[sel], np.ones(len(sel[0]))], 1)
    pc = X @ pose(im).T
    uv = (pc @ K.T)[:, :2] / pc[:, 2:3]
    photo = cv2.imread(os.path.join(photo_dir, im.name))
    n, w = len(uv), 1024  # remap needs < 32767 rows: lay the samples out as a 2-D block
    pad = -n % w
    mx = np.pad(uv[:, 0], (0, pad)).astype(np.float32).reshape(-1, w)
    my = np.pad(uv[:, 1], (0, pad)).astype(np.float32).reshape(-1, w)
    rgb = cv2.remap(photo, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).reshape(-1, 3)[:n]
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < photo.shape[1] - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < photo.shape[0] - 1)
    wk = wk * inside
    acc[sel] += rgb * wk[:, None]
    wsum[sel] += wk
    if k % 25 == 0:
        print(f"  colour {k + 1}/{len(imgs)}", flush=True)
ortho = np.clip(acc / np.maximum(wsum, 1e-6)[..., None] + 0.5, 0, 255).astype(np.uint8)
mask &= wsum > 0
del acc, wsum

# --- 3. georeference ------------------------------------------------------------------
lon_lat = [dji_meta.read_dji_meta(os.path.join(args.gps_images, im.name)) for im in imgs]
zone = int((lon_lat[0]["lon"] + 180) // 6) + 1
epsg = (32600 if lon_lat[0]["lat"] >= 0 else 32700) + zone
to_utm = pyproj.Transformer.from_crs(4326, epsg, always_xy=True)
utm = np.array([to_utm.transform(m["lon"], m["lat"]) for m in lon_lat])
src = centres[:, :2]
mu_s, mu_d = src.mean(0), utm.mean(0)
U, S, Vt = np.linalg.svd((utm - mu_d).T @ (src - mu_s) / len(src))
D = np.diag([1, np.sign(np.linalg.det(U @ Vt))])
R = U @ D @ Vt
s = np.trace(np.diag(S) @ D) / ((src - mu_s) ** 2).sum(1).mean()
t = mu_d - s * R @ mu_s
res = np.linalg.norm((s * (R @ src.T)).T + t - utm, axis=1)
print(f"georef: UTM zone {zone} (EPSG:{epsg}), scale {s:.5f}, rotation "
      f"{math.degrees(math.atan2(R[1, 0], R[0, 0])):.3f} deg, camera fit rmse {np.sqrt((res**2).mean()):.2f} m")
A = s * R  # model XY -> UTM; pixel (c, r) -> model (x0 + (c+.5)g, y1 - (r+.5)g)
a, b = A[:, 0] * gsd, -A[:, 1] * gsd
o = A @ np.array([x0 + 0.5 * gsd, y1 - 0.5 * gsd]) + t
ortho[~mask] = 0
cv2.imwrite(out + ".jpg", ortho, [cv2.IMWRITE_JPEG_QUALITY, 90])
with open(out + ".jgw", "w") as f:  # world file: A D B E C F
    f.write("\n".join(f"{v:.6f}" for v in (a[0], a[1], b[0], b[1], o[0], o[1])) + "\n")
with open(out + ".prj", "w") as f:
    f.write(pyproj.CRS.from_epsg(epsg).to_wkt(pyproj.enums.WktVersion.WKT1_ESRI))
with open(out + "_frame.json", "w") as f:  # model-frame placement, for draping onto meshes
    json.dump({"x0": float(x0), "y1": float(y1), "gsd": gsd, "width": OW, "height": OH, "epsg": epsg}, f)
prev = cv2.resize(ortho, (OW * 2000 // OH, 2000), interpolation=cv2.INTER_AREA)
cv2.imwrite(out + "_preview.jpg", prev, [cv2.IMWRITE_JPEG_QUALITY, 85])
print(f"wrote {out}.jpg {OW}x{OH} px @ {gsd * 100:.1f} cm (+ .jgw/.prj, _preview.jpg)")
