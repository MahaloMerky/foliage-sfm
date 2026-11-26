"""Feed learned-matcher correspondences into COLMAP (pycolmap) and score the reconstruction.

Learned matchers like LoFTR produce new keypoints for every pair, while COLMAP wants one
keypoint list per image and matches as index pairs. We quantize each image's keypoints
to a pixel grid so the same spot seen in several pairs becomes one keypoint (enabling
multi-view tracks), then let COLMAP do geometric verification and incremental mapping.
"""
import math
import os

import numpy as np

from . import dji_meta


def rot_points(pts, k, w, h):
    """Map points in a w x h image to np.rot90(img, k) coordinates (k counter-clockwise)."""
    k %= 4
    x, y = pts[:, 0], pts[:, 1]
    if k == 0:
        return pts.copy()
    if k == 1:
        return np.stack([y, w - 1 - x], 1)
    if k == 2:
        return np.stack([w - 1 - x, h - 1 - y], 1)
    return np.stack([h - 1 - y, x], 1)


def rot90_steps(meta_a, meta_b):
    """np.rot90 k that turns image B to the orientation of image A (from metadata yaw)."""
    if meta_a is None or meta_b is None or None in (meta_a["yaw"], meta_b["yaw"]):
        return 0
    d = (meta_b["yaw"] - meta_a["yaw"]) % 360
    return -int(round(d / 90)) % 4


def enu(metas):
    """Local east/north/up metres for each photo (relative to the first)."""
    lat0, lon0 = metas[0]["lat"], metas[0]["lon"]
    out = []
    for m in metas:
        e = math.radians(m["lon"] - lon0) * dji_meta._EARTH_R * math.cos(math.radians(lat0))
        n = math.radians(m["lat"] - lat0) * dji_meta._EARTH_R
        out.append((e, n, m["rel_alt"]))
    return np.array(out)


def gps_pairs(metas, max_dist):
    xyz = enu(metas)
    n = len(metas)
    return [(i, j) for i in range(n) for j in range(i + 1, n)
            if np.linalg.norm(xyz[i, :2] - xyz[j, :2]) <= max_dist]


class KeypointBank:
    """Per-image keypoint lists built by snapping coordinates to a grid."""

    def __init__(self, n_images, grid):
        self.grid = grid
        self.index = [dict() for _ in range(n_images)]
        self.points = [[] for _ in range(n_images)]

    def ids(self, img, pts):
        idx, table, plist = np.empty(len(pts), np.uint32), self.index[img], self.points[img]
        for t, (x, y) in enumerate(np.round(pts / self.grid).astype(np.int64)):
            key = (int(x), int(y))
            if key not in table:
                table[key] = len(plist)
                plist.append((key[0] * self.grid, key[1] * self.grid))
            idx[t] = table[key]
        return idx

    def array(self, img):
        return np.asarray(self.points[img], np.float32).reshape(-1, 2)


def match_pairs(imgs, metas, pairs, matcher, grid=2.0, log=print):
    """Run `matcher.match` on each pair (B rotated upright first). Returns bank, matches."""
    bank = KeypointBank(len(imgs), grid)
    matches = {}
    for n, (i, j) in enumerate(pairs):
        k = rot90_steps(metas[i], metas[j])
        hb, wb = imgs[j].shape[:2]
        pa, pb_rot = matcher.match(imgs[i], np.ascontiguousarray(np.rot90(imgs[j], k)))
        rh, rw = (hb, wb) if k % 2 == 0 else (wb, hb)
        pb = rot_points(pb_rot, -k, rw, rh)  # back to B's original pixel frame
        ia, ib = bank.ids(i, pa), bank.ids(j, pb)
        m = np.unique(np.stack([ia, ib], 1), axis=0)
        # a keypoint may only be matched once per pair: keep first occurrence on each side
        _, first_a = np.unique(m[:, 0], return_index=True)
        m = m[np.sort(first_a)]
        _, first_b = np.unique(m[:, 1], return_index=True)
        m = m[np.sort(first_b)]
        matches[(i, j)] = m
        log(f"  [{n + 1}/{len(pairs)}] {i}-{j} rot={k * 90:>3} matches={len(m)}")
    return bank, matches


def write_database(db_path, image_dir, names, bank, matches, pycolmap):
    if os.path.exists(db_path):
        os.remove(db_path)
    reader = pycolmap.ImageReaderOptions()
    pycolmap.import_images(db_path, image_dir, pycolmap.CameraMode.SINGLE, names, reader)
    db = pycolmap.Database.open(db_path)
    ids = {im.name: im.image_id for im in db.read_all_images()}
    for k, name in enumerate(names):
        db.write_keypoints(ids[name], bank.array(k))
    for (i, j), m in matches.items():
        db.write_matches(ids[names[i]], ids[names[j]], m)
    db.close()


def write_pairs(path, names, pairs):
    with open(path, "w") as f:
        f.writelines(f"{names[i]} {names[j]}\n" for i, j in pairs)


def umeyama(src, dst):
    """Similarity transform (s, R, t) minimising |s R src + t - dst|."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / xs.var(0).sum()
    return s, R, mu_d - s * R @ mu_s


def summarize(rec, names, metas):
    """Stats for one reconstruction, incl. camera-centre error vs GPS after Sim3 alignment."""
    regs = {im.name: im for im in rec.images.values() if im.has_pose}
    tracks = [p.track.length() for p in rec.points3D.values()]
    out = {"registered": len(regs), "points3D": len(rec.points3D),
           "mean_track_len": round(float(np.mean(tracks)), 2) if tracks else 0,
           "reproj_err_px": round(rec.compute_mean_reprojection_error(), 3),
           "registered_names": sorted(regs)}
    common = [k for k, n in enumerate(names) if n in regs]
    if len(common) >= 3:
        xyz = enu([metas[k] for k in range(len(names))])[common]
        centres = np.array([regs[names[k]].projection_center() for k in common])
        s, R, t = umeyama(centres, xyz)
        res = np.linalg.norm((s * (R @ centres.T)).T + t - xyz, axis=1)
        out["gps_rmse_m"] = round(float(np.sqrt((res ** 2).mean())), 3)
        out["gps_max_m"] = round(float(res.max()), 3)
    return out
