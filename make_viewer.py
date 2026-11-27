"""Write a standalone HTML point-cloud viewer for a COLMAP model (sparse or OpenMVS dense).

usage: python make_viewer.py <sparse_model_dir> <out.html> [dense.ply [max_points]]
Points keep their photo colours; cameras are drawn as red dots. Coordinates are shifted so
the scene centre is the origin, with Z up (the model is already metric/ENU-aligned when it
was built with GPS priors; otherwise only orientation may be arbitrary).
"""
import base64
import sys

import numpy as np
import pycolmap

from foliage.mvs_io import read_openmvs_ply

model_dir, out = sys.argv[1], sys.argv[2]
r = pycolmap.Reconstruction(model_dir)
P = np.array([p.xyz for p in r.points3D.values()], np.float64)
col = np.array([p.color for p in r.points3D.values()], np.uint8)
cams = np.array([im.projection_center() for im in r.images.values() if im.has_pose])

if len(sys.argv) > 3:  # show a dense cloud instead of the sparse points (same frame)
    P, col = read_openmvs_ply(sys.argv[3])
    max_pts = int(sys.argv[4]) if len(sys.argv) > 4 else 2_000_000
    if len(P) > max_pts:
        sel = np.random.default_rng(0).choice(len(P), max_pts, replace=False)
        P, col = P[sel], col[sel]

# drop far-away outliers so they don't wreck the zoom level
lo, hi = np.percentile(P, 0.5, axis=0), np.percentile(P, 99.5, axis=0)
pad = (hi - lo) * 0.1
keep = np.all((P >= lo - pad) & (P <= hi + pad), axis=1)
P, col = P[keep], col[keep]

# if the model isn't Z-up (no GPS priors), rotate so the camera plane's normal is +Z
c = cams - cams.mean(0)
n = np.linalg.svd(c)[2][2]
if n @ (cams.mean(0) - P.mean(0)) < 0:
    n = -n  # cameras are above the ground
z = np.array([0, 0, 1.0])
v, cth = np.cross(n, z), n @ z  # Rodrigues rotation taking n onto +Z
vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
Rz = np.eye(3) + vx + vx @ vx / (1 + cth)
centre = P.mean(0)
P = (P - centre) @ Rz.T
cams = (cams - centre) @ Rz.T

b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
html = """<!doctype html><html><head><meta charset="utf-8"><title>SfM model</title>
<style>body{margin:0;background:#111;color:#ddd;font:13px system-ui;overflow:hidden}
#hud{position:absolute;top:8px;left:10px;background:#000a;padding:8px 10px;border-radius:6px}
#hud b{color:#fff}</style></head><body>
<div id="hud"><b>%(title)s</b><br>%(npts)s points &middot; %(ncam)s cameras (red)<br>
drag = rotate &middot; right-drag = pan &middot; wheel = zoom<br>
point size: <input id="ps" type="range" min="0.05" max="1.5" step="0.05" value="%(psize)s">
<label><input id="cv" type="checkbox" checked> cameras</label></div>
<script type="importmap">{"imports":{"three":"https://unpkg.com/three@0.160.0/build/three.module.js",
"three/addons/":"https://unpkg.com/three@0.160.0/examples/jsm/"}}</script>
<script type="module">
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
// native base64 decoding via a data: URL (a per-character JS loop is far too slow on big clouds)
const dec = s => fetch('data:application/octet-stream;base64,' + s).then(r => r.arrayBuffer());
const [pb, cb, kb] = await Promise.all(["%(pts)s", "%(col)s", "%(cams)s"].map(dec));
const P = new Float32Array(pb), C = new Uint8Array(cb), K = new Float32Array(kb);
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x111111);
const cam = new THREE.PerspectiveCamera(50, innerWidth/innerHeight, 0.1, 5000);
cam.up.set(0,0,1);
const ren = new THREE.WebGLRenderer({antialias:true}); ren.setSize(innerWidth, innerHeight);
ren.setPixelRatio(devicePixelRatio); document.body.appendChild(ren.domElement);
const g = new THREE.BufferGeometry();
g.setAttribute('position', new THREE.BufferAttribute(P, 3));
g.setAttribute('color', new THREE.BufferAttribute(C, 3, true));
const mat = new THREE.PointsMaterial({size:%(psize)s, vertexColors:true});
scene.add(new THREE.Points(g, mat));
const gk = new THREE.BufferGeometry(); gk.setAttribute('position', new THREE.BufferAttribute(K, 3));
const cams = new THREE.Points(gk, new THREE.PointsMaterial({size:1.6, color:0xff3333}));
scene.add(cams);
g.computeBoundingSphere(); const R = g.boundingSphere.radius;
cam.position.set(0, -R*1.2, R*0.9);
const ctl = new OrbitControls(cam, ren.domElement); ctl.target.set(0,0,0); ctl.update();
ps.oninput = () => mat.size = +ps.value; cv.onchange = () => cams.visible = cv.checked;
addEventListener('resize', () => {cam.aspect = innerWidth/innerHeight; cam.updateProjectionMatrix();
  ren.setSize(innerWidth, innerHeight);});
(function loop(){requestAnimationFrame(loop); ren.render(scene, cam);})();
</script></body></html>""" % dict(title=model_dir.replace("\\", "/"), npts=f"{len(P):,}",
                                   ncam=len(cams), psize=0.12 if len(P) > 1e6 else 0.35, pts=b64(P.astype(np.float32)),
                                   col=b64(col), cams=b64(cams.astype(np.float32)))
with open(out, "w", encoding="utf-8") as f:
    f.write(html)
print(f"wrote {out}: {len(P):,} points, {len(cams)} cameras")
