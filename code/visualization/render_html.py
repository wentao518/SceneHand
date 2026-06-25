from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from code.common.contracts import CameraIntrinsics, GeometryEstimate, Trajectory


def _compact(values: np.ndarray, decimals: int = 5) -> str:
    return json.dumps(
        np.round(np.asarray(values), decimals).tolist(), separators=(",", ":")
    )


def _world(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ transform[:3, :3].T + transform[:3, 3]


def _three_coordinates(points: np.ndarray) -> np.ndarray:
    result = np.asarray(points, dtype=np.float32).copy()
    result[..., 1:] *= -1.0
    return result


def render_html_viewer(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: CameraIntrinsics,
    geometry: GeometryEstimate,
    trajectory: Trajectory,
    instruction: str,
    output_path: Path | str,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    scene_points = np.asarray(geometry.scene_points, dtype=np.float32)
    scene_colors = np.asarray(geometry.scene_colors)
    if len(scene_points) > 30000:
        indices = np.linspace(0, len(scene_points) - 1, 30000, dtype=np.int32)
        scene_points, scene_colors = scene_points[indices], scene_colors[indices]
    if np.issubdtype(scene_colors.dtype, np.floating) and scene_colors.size:
        if scene_colors.max() <= 1.0:
            scene_colors = scene_colors * 255.0
    scene_colors = np.clip(scene_colors, 0, 255).astype(np.uint8)[:, ::-1]

    frame_indices = np.unique(
        np.linspace(0, len(trajectory.hand_transforms) - 1, 32, dtype=np.int32)
    )
    hand_frames = np.stack([
        _three_coordinates(trajectory.hand_vertices_per_frame[index])
        for index in frame_indices
    ])
    object_points_local = np.asarray(trajectory.object_points_local)
    object_colors = np.asarray(geometry.object_colors)
    if len(object_points_local) > 5000:
        object_indices = np.linspace(0, len(object_points_local) - 1, 5000, dtype=np.int32)
        object_points_local = object_points_local[object_indices]
        object_colors = object_colors[object_indices]
    object_frames = np.stack([
        _three_coordinates(_world(trajectory.object_transforms[index], object_points_local))
        for index in frame_indices
    ])
    if np.issubdtype(object_colors.dtype, np.floating) and object_colors.size:
        if object_colors.max() <= 1.0:
            object_colors = object_colors * 255.0
    object_colors = np.clip(object_colors, 0, 255).astype(np.uint8)[:, ::-1]
    primitive_types = [trajectory.primitive_types[index] for index in frame_indices]
    center = _three_coordinates(np.asarray(geometry.object_center)[None])[0]
    yfov = 2.0 * np.arctan(rgb.shape[0] / (2.0 * intrinsics.fy)) * 180.0 / np.pi

    data = {
        "scenePoints": json.loads(_compact(_three_coordinates(scene_points))),
        "sceneColors": scene_colors.reshape(-1).tolist(),
        "handFrames": json.loads(_compact(hand_frames)),
        "handFaces": np.asarray(trajectory.mano_faces, dtype=np.int32).reshape(-1).tolist(),
        "objectFrames": json.loads(_compact(object_frames)),
        "objectColors": object_colors.reshape(-1).tolist(),
        "primitiveTypes": primitive_types,
        "target": np.round(center, 5).tolist(),
        "yfov": float(yfov),
        "fps": int(trajectory.fps),
        "instruction": instruction,
    }
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Interactive 3D trajectory</title>
<style>
html,body{{margin:0;width:100%;height:100%;overflow:hidden;background:#000;color:#fff;font:16px sans-serif}}
#info{{position:absolute;top:16px;left:18px;z-index:2;background:#000a;padding:10px 14px;border-radius:6px}}
#controls{{position:absolute;bottom:18px;left:50%;transform:translateX(-50%);z-index:2;display:flex;gap:12px;align-items:center;background:#000b;padding:10px 14px;border-radius:6px}}
#timeline{{width:min(65vw,900px)}} #offline{{display:none;color:#ff8a80;margin-top:6px}}
</style></head><body>
<div id="info"><div>{instruction}</div><div id="primitive"></div><div id="offline">Three.js CDN 加载失败，需要联网。</div></div>
<div id="controls"><button id="play">播放</button><input id="timeline" type="range" min="0" max="31" value="0"><span id="frame"></span></div>
<script>window.cdnFailed=()=>document.getElementById('offline').style.display='block';</script>
<script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js" onerror="cdnFailed()"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.160.0/examples/js/controls/OrbitControls.js" onerror="cdnFailed()"></script>
<script>
const data={payload};
if(window.THREE){{
document.getElementById('offline').style.display='none';
const scene=new THREE.Scene(); scene.background=new THREE.Color(0x000000);
const camera=new THREE.PerspectiveCamera(data.yfov,innerWidth/innerHeight,0.02,20);
camera.position.set(0,0,0); camera.lookAt(...data.target);
const renderer=new THREE.WebGLRenderer({{antialias:true}}); renderer.setSize(innerWidth,innerHeight); renderer.setPixelRatio(devicePixelRatio); document.body.appendChild(renderer.domElement);
const controls=window.THREE.OrbitControls?new THREE.OrbitControls(camera,renderer.domElement):null;
if(controls){{controls.target.set(...data.target); controls.update();}}
scene.add(new THREE.HemisphereLight(0xffffff,0x444444,2.5));
const axes=new THREE.AxesHelper(0.2);
axes.position.set(...data.target);
scene.add(axes);
function attribute(values,itemSize,normalized=false){{return new THREE.BufferAttribute(new (normalized?Uint8Array:Float32Array)(values.flat(Infinity)),itemSize,normalized)}}
const sg=new THREE.BufferGeometry(); sg.setAttribute('position',attribute(data.scenePoints,3)); sg.setAttribute('color',attribute(data.sceneColors,3,true));
scene.add(new THREE.Points(sg,new THREE.PointsMaterial({{size:0.015,vertexColors:true}})));
const hg=new THREE.BufferGeometry(); hg.setAttribute('position',attribute(data.handFrames[0],3)); hg.setIndex(data.handFaces); hg.computeVertexNormals();
const hand=new THREE.Mesh(hg,new THREE.MeshStandardMaterial({{color:0xdbb596,roughness:0.75,side:THREE.DoubleSide}})); scene.add(hand);
const og=new THREE.BufferGeometry(); og.setAttribute('position',attribute(data.objectFrames[0],3)); og.setAttribute('color',attribute(data.objectColors,3,true));
scene.add(new THREE.Points(og,new THREE.PointsMaterial({{size:0.012,vertexColors:true}})));
const slider=document.getElementById('timeline'), label=document.getElementById('frame'), primitive=document.getElementById('primitive'), play=document.getElementById('play'); slider.max=data.handFrames.length-1;
let current=0,playing=false,last=0;
function showFrame(index){{current=index; slider.value=index; hg.attributes.position.array.set(data.handFrames[index].flat()); hg.attributes.position.needsUpdate=true; hg.computeVertexNormals(); og.attributes.position.array.set(data.objectFrames[index].flat()); og.attributes.position.needsUpdate=true; primitive.textContent='Primitive: '+data.primitiveTypes[index]; label.textContent=(index+1)+' / '+data.handFrames.length;}}
slider.oninput=()=>showFrame(Number(slider.value)); play.onclick=()=>{{playing=!playing;play.textContent=playing?'暂停':'播放'}}; showFrame(0);
function animate(now){{requestAnimationFrame(animate);if(playing&&now-last>=1000/data.fps){{showFrame((current+1)%data.handFrames.length);last=now}}if(controls)controls.update();renderer.render(scene,camera)}} requestAnimationFrame(animate);
addEventListener('resize',()=>{{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight)}});
}}
</script></body></html>"""
    output_path.write_text(html, encoding="utf-8")
