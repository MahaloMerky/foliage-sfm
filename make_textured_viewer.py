"""3D viewer: a mesh with the orthophoto draped on it from above (nadir projection).

usage: python make_textured_viewer.py <mesh.obj|.ply> <orthophoto.jpg> <sparse_model_dir> <out.html>
Needs <orthophoto>_frame.json (written by make_ortho.py) to place the image in the model frame.
Top surfaces get full orthophoto detail; steep sides are stretched (fine for nadir surveys).
"""
import base64
import json
import os
import sys

import numpy as np
import pycolmap
import trimesh

mesh_path, ortho, model_dir, out = sys.argv[1:5]
frame = json.load(open(os.path.splitext(ortho)[0] + "_frame.json"))
m = trimesh.load(mesh_path, force="mesh", process=False)
m.merge_vertices(merge_tex=True, merge_norm=True)  # drop OBJ seam duplicates; UVs are recomputed
V = np.asarray(m.vertices, np.float64)
F = np.asarray(m.faces, np.uint32)

r = pycolmap.Reconstruction(model_dir)
cams = np.array([im.projection_center() for im in r.images.values() if im.has_pose])
centre = np.array([*cams[:, :2].mean(0), cams[:, 2].mean() - 60])
uv = np.stack([(V[:, 0] - frame["x0"]) / (frame["width"] * frame["gsd"]),
               (frame["y1"] - V[:, 1]) / (frame["height"] * frame["gsd"])], 1)

b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
img_b64 = base64.b64encode(open(ortho, "rb").read()).decode()
html = """<!doctype html><html><head><meta charset="utf-8"><title>Textured model</title>
<style>body{margin:0;background:#1a1d22;color:#ddd;font:13px system-ui;overflow:hidden}
#hud{position:absolute;top:8px;left:10px;background:#000a;padding:8px 10px;border-radius:6px}
#hud b{color:#fff}#load{position:absolute;inset:0;display:grid;place-items:center;font-size:16px}</style>
</head><body><div id="load">loading…</div>
<div id="hud"><b>Mesh + orthophoto texture</b> &middot; <span id="info"></span><br>
drag = rotate &middot; right-drag = pan &middot; wheel = zoom<br>
<label><input id="cv" type="checkbox"> cameras</label>
<label><input id="wf" type="checkbox"> wireframe</label>
<button id="top">top view</button> <button id="obl">oblique</button>
<label>height &times; <input id="ex" type="range" min="1" max="4" step="0.5" value="1"></label></div>
<script type="importmap">{"imports":{"three":"https://unpkg.com/three@0.160.0/build/three.module.js",
"three/addons/":"https://unpkg.com/three@0.160.0/examples/jsm/"}}</script>
<script type="module">
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
const fail = m => { const d = document.getElementById('load'); if (d) d.textContent = 'error: ' + m; };
addEventListener('error', e => fail(e.message)); addEventListener('unhandledrejection', e => fail(e.reason));
const dec = s => fetch('data:application/octet-stream;base64,' + s).then(r => r.arrayBuffer());
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x1a1d22);
const cam = new THREE.PerspectiveCamera(45, innerWidth/innerHeight, 0.5, 5000); cam.up.set(0,0,1);
const ren = new THREE.WebGLRenderer({antialias:true}); ren.setSize(innerWidth, innerHeight);
ren.setPixelRatio(devicePixelRatio); ren.outputColorSpace = THREE.SRGBColorSpace;
document.body.appendChild(ren.domElement);
const ctl = new OrbitControls(cam, ren.domElement);
const [pos, idx, uv, K] = await Promise.all(["%(pos)s", "%(idx)s", "%(uv)s", "%(cams)s"].map(dec));
const g = new THREE.BufferGeometry();
g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pos), 3));
g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(uv), 2));
g.setIndex(new THREE.BufferAttribute(new Uint32Array(idx), 1));
load.textContent = 'loading orthophoto texture…';
const img = new Image(); img.src = 'data:image/jpeg;base64,%(img)s'; await img.decode();
const max = ren.capabilities.maxTextureSize; let src = img;
if (Math.max(img.width, img.height) > max) {  // shrink to what this GPU can hold
  const s = max / Math.max(img.width, img.height), c = document.createElement('canvas');
  c.width = Math.floor(img.width * s); c.height = Math.floor(img.height * s);
  c.getContext('2d').drawImage(img, 0, 0, c.width, c.height); src = c;
}
const tex = new THREE.Texture(src); tex.colorSpace = THREE.SRGBColorSpace; tex.flipY = false;
tex.anisotropy = ren.capabilities.getMaxAnisotropy(); tex.needsUpdate = true;
const mat = new THREE.MeshBasicMaterial({map: tex, side: THREE.DoubleSide});
const mesh = new THREE.Mesh(g, mat); scene.add(mesh);
const gk = new THREE.BufferGeometry(); gk.setAttribute('position', new THREE.BufferAttribute(new Float32Array(K), 3));
const camPts = new THREE.Points(gk, new THREE.PointsMaterial({size:1.5, color:0xff3333}));
camPts.visible = false; scene.add(camPts);
g.computeBoundingBox(); const box = g.boundingBox, sz = box.getSize(new THREE.Vector3());
const R = Math.max(sz.x, sz.y) / 2; ctl.target.copy(box.getCenter(new THREE.Vector3()));
info.textContent = `${(idx.byteLength/12/1e3).toFixed(0)}k faces, ${sz.x.toFixed(0)} x ${sz.y.toFixed(0)} m, texture ${src.width}x${src.height}`;
function top(){ const t = ctl.target; cam.position.set(t.x, t.y - 0.01, t.z + R*2.2); ctl.update(); }
function oblique(){ const t = ctl.target; cam.position.set(t.x + R*0.5, t.y - R*0.8, t.z + R*0.55); ctl.update(); }
document.getElementById('top').onclick = top; obl.onclick = oblique;
cv.onchange = () => camPts.visible = cv.checked; wf.onchange = () => mat.wireframe = wf.checked;
ex.oninput = () => { mesh.scale.z = +ex.value; };
addEventListener('resize', () => {cam.aspect = innerWidth/innerHeight; cam.updateProjectionMatrix();
  ren.setSize(innerWidth, innerHeight);});
oblique(); load.remove();
(function loop(){ requestAnimationFrame(loop); ren.render(scene, cam); })();
</script></body></html>""" % dict(pos=b64((V - centre).astype(np.float32)), idx=b64(F), uv=b64(uv.astype(np.float32)),
                                   cams=b64((cams - centre).astype(np.float32)), img=img_b64)
with open(out, "w", encoding="utf-8") as f:
    f.write(html)
print(f"wrote {out} ({len(html) / 1e6:.1f} MB): {len(F):,} faces, {len(V):,} vertices")
