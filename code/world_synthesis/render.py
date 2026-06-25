from __future__ import annotations

import base64
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pyrender
import trimesh

from .io import resample_frames


def _camera_pose(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return an OpenGL camera pose for camera-coordinate world axes (Y down)."""
    backward = np.asarray(eye, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    backward /= max(np.linalg.norm(backward), 1e-8)
    right = np.cross(np.asarray([0.0, -1.0, 0.0]), backward)
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(np.asarray([1.0, 0.0, 0.0]), backward)
    right /= np.linalg.norm(right)
    up = np.cross(backward, right)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((right, up, backward))
    pose[:3, 3] = eye
    return pose


def _add_trimesh_scene(scene: pyrender.Scene, path: Path) -> None:
    loaded = trimesh.load(path, force="scene")
    if isinstance(loaded, trimesh.Trimesh):
        loaded = trimesh.Scene(loaded)
    for node_name in loaded.graph.nodes_geometry:
        transform, geometry_name = loaded.graph[node_name]
        geometry = loaded.geometry[geometry_name]
        if not isinstance(geometry, trimesh.Trimesh):
            continue
        if hasattr(geometry.visual, "material"):
            geometry.visual.material.doubleSided = True
        scene.add(pyrender.Mesh.from_trimesh(geometry, smooth=False), pose=transform, name=node_name)


def _sky_sphere(path: Path, center: np.ndarray) -> tuple[pyrender.Mesh, np.ndarray]:
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise OSError(f"failed to read skybox: {path}")
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    sphere = trimesh.creation.uv_sphere(radius=50.0, count=[64, 32])
    sphere.faces = sphere.faces[:, ::-1]
    unit = np.asarray(sphere.vertices, dtype=np.float64) / 50.0
    uv = np.column_stack((
        0.5 + np.arctan2(unit[:, 2], unit[:, 0]) / (2.0 * np.pi),
        0.5 - np.arcsin(np.clip(unit[:, 1], -1.0, 1.0)) / np.pi,
    )).astype(np.float32)
    material = pyrender.MetallicRoughnessMaterial(
        baseColorTexture=pyrender.Texture(source=image, source_channels="RGB"),
        metallicFactor=0.0,
        roughnessFactor=1.0,
        doubleSided=True,
    )
    primitive = pyrender.Primitive(
        positions=np.asarray(sphere.vertices, dtype=np.float32),
        indices=np.asarray(sphere.faces, dtype=np.int32),
        texcoord_0=uv,
        material=material,
    )
    pose = np.eye(4)
    pose[:3, 3] = center
    return pyrender.Mesh([primitive]), pose


def export_world_snapshot(
    scene_mesh_path: Path,
    output_path: Path,
    hand_vertices: np.ndarray,
    hand_faces: np.ndarray,
    object_points: np.ndarray,
    object_colors: np.ndarray,
) -> None:
    loaded = trimesh.load(scene_mesh_path, force="scene")
    if isinstance(loaded, trimesh.Trimesh):
        loaded = trimesh.Scene(loaded)
    hand = trimesh.Trimesh(
        vertices=hand_vertices,
        faces=hand_faces,
        vertex_colors=np.tile(np.asarray([[219, 181, 150, 255]], dtype=np.uint8), (len(hand_vertices), 1)),
        process=False,
    )
    colors = np.column_stack((object_colors, np.full(len(object_colors), 255, dtype=np.uint8)))
    loaded.add_geometry(hand, node_name="mano_hand_final")
    loaded.add_geometry(trimesh.points.PointCloud(object_points, colors=colors), node_name="object_final")
    loaded.export(output_path)


def render_world_video(
    scene_mesh_path: Path,
    output_path: Path,
    trajectory: dict[str, object],
    intrinsics: object,
    image_shape: tuple[int, int],
    skybox_path: Path | None = None,
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
) -> dict[str, object]:
    started = time.perf_counter()
    motion_frames, hold_frames, orbit_frames = 96, 30, 120
    hand_frames = resample_frames(np.asarray(trajectory["handFrames"]), motion_frames)
    object_frames = resample_frames(np.asarray(trajectory["objectFrames"]), motion_frames)
    target = np.asarray(trajectory["target"], dtype=np.float64)
    hand_faces = np.asarray(trajectory["handFaces"], dtype=np.int32)
    object_colors = np.asarray(trajectory["objectColors"], dtype=np.uint8)

    scene = pyrender.Scene(bg_color=[18, 20, 24, 255], ambient_light=[0.55, 0.55, 0.55])
    _add_trimesh_scene(scene, scene_mesh_path)
    if skybox_path is not None and skybox_path.is_file():
        sky_mesh, sky_pose = _sky_sphere(skybox_path, target)
        scene.add(sky_mesh, pose=sky_pose, name="generated_skybox")
    source_h, source_w = image_shape
    yfov = 2.0 * math.atan(source_h / (2.0 * intrinsics.fy))
    camera = pyrender.PerspectiveCamera(yfov=yfov, aspectRatio=width / height, znear=0.05, zfar=100.0)
    light = pyrender.DirectionalLight(color=np.ones(3), intensity=2.0)
    fill = pyrender.DirectionalLight(color=np.asarray([0.75, 0.82, 1.0]), intensity=1.2)
    renderer = pyrender.OffscreenRenderer(width, height)
    temp_dir = Path(tempfile.mkdtemp(prefix="world_frames_"))
    # Exact source RGB camera pose. OpenGL cameras look down local -Z and use
    # local +Y as up, while the RGB-D camera frame has +Z forward and +Y down.
    fixed_pose = np.diag([1.0, -1.0, -1.0, 1.0])
    radius = max(0.8, float(np.linalg.norm(target)))
    frame_count = motion_frames + hold_frames + orbit_frames
    try:
        for frame_index in range(frame_count):
            trajectory_index = min(frame_index, motion_frames - 1)
            hand = trimesh.Trimesh(
                vertices=hand_frames[trajectory_index],
                faces=hand_faces,
                vertex_colors=np.tile(np.asarray([[219, 181, 150, 255]], dtype=np.uint8), (len(hand_frames[trajectory_index]), 1)),
                process=False,
            )
            hand_node = scene.add(pyrender.Mesh.from_trimesh(hand, smooth=True), name="mano_hand")
            object_node = scene.add(
                pyrender.Mesh.from_points(object_frames[trajectory_index], colors=object_colors),
                name="object_points",
            )
            if frame_index < motion_frames + hold_frames:
                pose = fixed_pose
            else:
                orbit_index = frame_index - motion_frames - hold_frames
                theta = 2.0 * math.pi * orbit_index / orbit_frames
                start_vector = -target.copy()
                start_vector[1] = 0.0
                horizontal_radius = max(radius, np.linalg.norm(start_vector))
                start_angle = math.atan2(start_vector[2], start_vector[0])
                angle = start_angle + theta
                eye = target + np.asarray([
                    horizontal_radius * math.cos(angle),
                    -0.32 * horizontal_radius * math.sin(theta),
                    horizontal_radius * math.sin(angle),
                ])
                pose = _camera_pose(eye, target)
            camera_node = scene.add(camera, pose=pose, name="orbit_camera")
            light_node = scene.add(light, pose=pose)
            fill_pose = pose.copy()
            fill_pose[:3, 3] += np.asarray([0.3, -0.2, 0.0])
            fill_node = scene.add(fill, pose=fill_pose)
            color, _ = renderer.render(
                scene,
                flags=pyrender.RenderFlags.RGBA | pyrender.RenderFlags.SKIP_CULL_FACES,
            )
            frame = cv2.cvtColor(color[:, :, :3], cv2.COLOR_RGB2BGR)
            phase = "trajectory" if frame_index < motion_frames else ("hold" if frame_index < motion_frames + hold_frames else "orbit")
            cv2.putText(frame, f"3D WORLD  {phase.upper()}  {frame_index + 1}/{frame_count}", (32, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imwrite(str(temp_dir / f"{frame_index:04d}.png"), frame)
            for node in (camera_node, light_node, fill_node, hand_node, object_node):
                scene.remove_node(node)
    finally:
        renderer.delete()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg", "-y", "-framerate", str(fps), "-i", str(temp_dir / "%04d.png"),
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(output_path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr[-2000:])
    for frame_path in temp_dir.glob("*.png"):
        frame_path.unlink()
    temp_dir.rmdir()
    return {
        "frames": frame_count,
        "fps": fps,
        "resolution": [width, height],
        "seconds": time.perf_counter() - started,
        "skybox": str(skybox_path) if skybox_path else None,
    }


def write_world_html(
    output_path: Path,
    scene_mesh_path: Path,
    trajectory: dict[str, object],
    skybox_path: Path | None = None,
) -> None:
    glb_uri = "data:model/gltf-binary;base64," + base64.b64encode(scene_mesh_path.read_bytes()).decode("ascii")
    hand_frames = np.asarray(trajectory["handFrames"], dtype=np.float32)
    object_frames = np.asarray(trajectory["objectFrames"], dtype=np.float32)
    # Convert camera coordinates to Three.js coordinates.
    hand_frames[..., 1:] *= -1
    object_frames[..., 1:] *= -1
    target = np.asarray(trajectory["target"], dtype=np.float32).copy()
    target[1:] *= -1
    payload = {
        "glb": glb_uri,
        "handFrames": np.round(hand_frames, 5).tolist(),
        "handFaces": np.asarray(trajectory["handFaces"], dtype=np.int32).reshape(-1).tolist(),
        "objectFrames": np.round(object_frames, 5).tolist(),
        "objectColors": np.asarray(trajectory["objectColors"], dtype=np.uint8).reshape(-1).tolist(),
        "target": target.tolist(),
        "instruction": trajectory.get("instruction", "3D hand trajectory"),
    }
    sky_uri = None
    if skybox_path is not None and skybox_path.is_file():
        mime = "image/png" if skybox_path.suffix.lower() == ".png" else "image/jpeg"
        sky_uri = f"data:{mime};base64," + base64.b64encode(skybox_path.read_bytes()).decode("ascii")
    payload["skybox"] = sky_uri
    data = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    html = f'''<!doctype html><html><head><meta charset="utf-8"><title>3D World Animation</title>
<style>html,body{{margin:0;width:100%;height:100%;overflow:hidden;background:#111;color:white;font-family:sans-serif}}#hud{{position:absolute;z-index:2;left:18px;top:16px;background:#000b;padding:12px;border-radius:8px}}#bar{{position:absolute;z-index:2;left:15%;right:15%;bottom:20px}}input{{width:100%}}</style></head>
<body><div id="hud"><b>{payload['instruction']}</b><div>Drag: orbit | Wheel: zoom | <span id="frame"></span></div></div><div id="bar"><input id="timeline" type="range" min="0" max="31" value="0"></div>
<script type="importmap">{{"imports":{{"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js","three/addons/":"https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"}}}}</script>
<script type="module">import * as THREE from 'three';import{{OrbitControls}}from'three/addons/controls/OrbitControls.js';import{{GLTFLoader}}from'three/addons/loaders/GLTFLoader.js';
const d={data};const scene=new THREE.Scene();scene.background=new THREE.Color(0x17191d);const camera=new THREE.PerspectiveCamera(45,innerWidth/innerHeight,.05,100);camera.position.set(0,0,0);const renderer=new THREE.WebGLRenderer({{antialias:true}});renderer.setSize(innerWidth,innerHeight);renderer.setPixelRatio(devicePixelRatio);renderer.outputColorSpace=THREE.SRGBColorSpace;document.body.appendChild(renderer.domElement);const controls=new OrbitControls(camera,renderer.domElement);controls.target.set(...d.target);controls.update();scene.add(new THREE.HemisphereLight(0xffffff,0x444444,2.5));new GLTFLoader().load(d.glb,g=>{{g.scene.scale.set(1,-1,-1);g.scene.traverse(o=>{{if(o.isMesh)o.material=new THREE.MeshBasicMaterial({{vertexColors:!!o.geometry.attributes.color,side:THREE.DoubleSide,color:0xffffff}})}});scene.add(g.scene)}});if(d.skybox)new THREE.TextureLoader().load(d.skybox,t=>{{t.mapping=THREE.EquirectangularReflectionMapping;t.colorSpace=THREE.SRGBColorSpace;scene.background=t}});
const hg=new THREE.BufferGeometry();hg.setAttribute('position',new THREE.Float32BufferAttribute(d.handFrames[0].flat(),3));hg.setIndex(d.handFaces);hg.computeVertexNormals();const hand=new THREE.Mesh(hg,new THREE.MeshStandardMaterial({{color:0xdbb596,roughness:.75,side:THREE.DoubleSide}}));scene.add(hand);const og=new THREE.BufferGeometry();og.setAttribute('position',new THREE.Float32BufferAttribute(d.objectFrames[0].flat(),3));og.setAttribute('color',new THREE.Uint8BufferAttribute(d.objectColors,3,true));const obj=new THREE.Points(og,new THREE.PointsMaterial({{size:.01,vertexColors:true}}));scene.add(obj);const slider=document.getElementById('timeline');const label=document.getElementById('frame');function show(i){{hg.attributes.position.array.set(d.handFrames[i].flat());hg.attributes.position.needsUpdate=true;hg.computeVertexNormals();og.attributes.position.array.set(d.objectFrames[i].flat());og.attributes.position.needsUpdate=true;label.textContent=`frame ${{i+1}}/${{d.handFrames.length}}`}}slider.max=d.handFrames.length-1;slider.oninput=()=>show(+slider.value);show(0);function animate(){{requestAnimationFrame(animate);controls.update();renderer.render(scene,camera)}}animate();addEventListener('resize',()=>{{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight)}});</script></body></html>'''
    output_path.write_text(html, encoding="utf-8")
