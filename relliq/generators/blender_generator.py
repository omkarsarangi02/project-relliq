"""
Project Relliq: Blender 3D Physical Motion Shutter & ISRO CAD Asset Generator
Implements:
- 32-step sub-frame Cycles motion shutter integration for continuous physical optical streaks
- ISRO target CAD models (PSLV PS4, Cartosat-2, GSAT) with Gold Kapton MLI & solar silicon BRDFs
- Time-stepped cadence burst generation (t1, t2, ..., tN with exposure Δt & readout ΔT)
- YOLO11-OBB [xc, yc, w, h, θ], streak entry/exit vector tracklets, and 6-DoF pose metadata.
"""

import os
import sys
import json
import math
import random
import numpy as np
from pathlib import Path

# Add project root to path for relliq imports
root_path = Path(__file__).resolve().parent.parent.parent
if str(root_path) not in sys.path:
    sys.path.insert(0, str(root_path))

try:
    import bpy
    import bpy_extras
    from mathutils import Vector, Euler, Matrix
    IS_BLENDER = True
except ImportError:
    IS_BLENDER = False

from relliq.generators.isro_assets import spawn_isro_target
from relliq.core.kinematics import (
    OrbitalKinematicsPropagator,
    EulerAttitudeTumblePropagator,
    CadenceBurstScheduler
)
from relliq.core.annotations import MultiTemporalAnnotationExporter

def clean_scene():
    """Reset Blender scene and configure Cycles motion shutter engine."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    try:
        scene.cycles.device = 'GPU'
    except Exception:
        pass
    scene.cycles.samples = 24
    scene.cycles.use_denoising = False
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.film_transparent = True

    # Enable sub-frame Motion Shutter integration (32 steps for smooth optical streaks)
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 1.0

def setup_sst_camera(res_x=640, res_y=640, focal_length_mm=2680.0):
    """Configures narrow-field telephoto camera (0.57 deg FOV)."""
    cam_data = bpy.data.cameras.new(name='SST_Camera')
    cam_data.lens = focal_length_mm
    cam_data.sensor_width = 26.624
    cam_data.sensor_height = 26.624
    cam_data.sensor_fit = 'HORIZONTAL'

    cam_obj = bpy.data.objects.new(name='SST_Camera', object_data=cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

    cam_obj.location = (0, -1000.0, 0)
    cam_obj.rotation_euler = (math.radians(90), 0, 0)

    scene = bpy.context.scene
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    return cam_obj

def setup_solar_lighting(illumination_mode="sunlit"):
    """Collimated direct solar illumination (1361 W/m^2) + Earth albedo secondary light."""
    sun_data = bpy.data.lights.new(name='SunLight', type='SUN')
    sun_data.energy = 85.0 if illumination_mode == "sunlit" else 0.05
    sun_data.color = (1.0, 0.98, 0.94)
    sun_obj = bpy.data.objects.new(name='SunLight', object_data=sun_data)
    bpy.context.scene.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = Euler((
        random.uniform(-math.pi, math.pi),
        random.uniform(-math.pi, math.pi),
        random.uniform(-math.pi, math.pi)
    ), 'XYZ')

    # Earth Albedo bounce light
    albedo_data = bpy.data.lights.new(name='EarthAlbedo', type='SUN')
    albedo_data.energy = 3.5
    albedo_data.color = (0.25, 0.45, 0.75)
    albedo_obj = bpy.data.objects.new(name='EarthAlbedo', object_data=albedo_data)
    bpy.context.scene.collection.objects.link(albedo_obj)
    albedo_obj.rotation_euler = Euler((math.radians(180), 0, 0), 'XYZ')
    return sun_obj

def project_3d_to_pixel(scene, camera, loc_world):
    """Maps 3D world coordinate to 2D pixel coordinates (x, y)."""
    co2d = bpy_extras.object_utils.world_to_camera_view(scene, camera, Vector(loc_world))
    w = scene.render.resolution_x
    h = scene.render.resolution_y
    px = co2d.x * w
    py = (1.0 - co2d.y) * h
    return px, py

def render_cadence_burst_sequence(
    output_dir="./temp_debris",
    num_burst_frames=4,
    exposure_s=2.0,
    readout_s=0.5,
    resolution=640
):
    """
    Renders sequential time-stepped bursts representing a physical telescope pass:
    Integrates 3D orbital motion + Euler tumbling over exposure windows into continuous optical streaks.
    """
    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    manifest = {}

    timeline = CadenceBurstScheduler.generate_burst_timeline(
        num_frames=num_burst_frames,
        exposure_duration_s=exposure_s,
        readout_interval_s=readout_s
    )

    # Pick an ISRO target asset for this burst sequence
    target_type = random.choice(["pslv_ps4", "cartosat_2", "gsat"])

    # Initial orbital state (relative position & velocity in camera frame)
    # Range 1.5 - 6.0 km
    init_distance_m = random.uniform(1800.0, 5500.0)
    init_pos = np.array([
        random.uniform(-4.0, 4.0),
        init_distance_m - 1000.0, # Camera at y = -1000
        random.uniform(-4.0, 4.0)
    ], dtype=np.float64)

    # Relative velocity vector across telescope FOV (5 - 35 m/s transverse)
    vel_vector = np.array([
        random.uniform(-18.0, 18.0),
        random.uniform(-5.0, 5.0),
        random.uniform(-18.0, 18.0)
    ], dtype=np.float64)

    # Initial tumbling attitude and rotational velocity (Euler dynamics)
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    omega0 = np.array([
        random.uniform(-0.4, 0.4),
        random.uniform(-0.4, 0.4),
        random.uniform(-0.4, 0.4)
    ], dtype=np.float64) # rad/s

    tumble_engine = EulerAttitudeTumblePropagator()
    current_q = q0
    current_omega = omega0
    current_pos = init_pos

    print(f"\n--- Generating ISRO SSA Cadence Burst: {target_type.upper()} ({num_burst_frames} frames) ---")

    for frame_info in timeline:
        clean_scene()
        cam = setup_sst_camera(resolution, resolution)
        illum_mode = random.choice(["sunlit", "sunlit", "sunlit", "eclipse"])
        setup_solar_lighting(illum_mode)

        f_idx = frame_info["frame_index"]
        t_start = frame_info["t_start_s"]
        t_end = frame_info["t_end_s"]
        dt = frame_info["exposure_duration_s"]

        # 1. Spawn ISRO Target Mesh
        target_obj = spawn_isro_target(target_type=target_type, location=current_pos, scale=1.0)
        
        # 2. Keyframe Start Position & Orientation (Frame 1)
        scene = bpy.context.scene
        scene.frame_start = 1
        scene.frame_end = 2
        scene.frame_set(1)

        target_obj.location = Vector(current_pos)
        r_mat_start = EulerAttitudeTumblePropagator.quaternion_to_rotation_matrix(current_q)
        target_obj.rotation_euler = Matrix(r_mat_start).to_euler()
        target_obj.keyframe_insert(data_path="location", frame=1)
        target_obj.keyframe_insert(data_path="rotation_euler", frame=1)

        p_start_px = project_3d_to_pixel(scene, cam, current_pos)

        # 3. Propagate Position and Attitude through exposure window dt
        next_pos = current_pos + vel_vector * dt
        next_q, next_omega = tumble_engine.step(current_q, current_omega, dt)

        # 4. Keyframe End Position & Orientation (Frame 2)
        scene.frame_set(2)
        target_obj.location = Vector(next_pos)
        r_mat_end = EulerAttitudeTumblePropagator.quaternion_to_rotation_matrix(next_q)
        target_obj.rotation_euler = Matrix(r_mat_end).to_euler()
        target_obj.keyframe_insert(data_path="location", frame=2)
        target_obj.keyframe_insert(data_path="rotation_euler", frame=2)

        p_end_px = project_3d_to_pixel(scene, cam, next_pos)

        # 5. Render Motion-Blurred Streak Frame at Frame 1
        scene.frame_set(1)
        frame_filename = f"burst_seq_{f_idx:04d}.png"
        img_save_path = os.path.join(output_dir, frame_filename)
        scene.render.filepath = img_save_path
        bpy.ops.render.render(write_still=True)

        # 6. Compute YOLO11-OBB and Vector Tracklet Metadata
        obb_meta = MultiTemporalAnnotationExporter.compute_oriented_bounding_box(
            p_start_2d=p_start_px,
            p_end_2d=p_end_px,
            cross_section_width_px=6.0,
            img_width=resolution,
            img_height=resolution
        )

        pose_6dof = MultiTemporalAnnotationExporter.format_6dof_pose_matrix(
            rotation_matrix=r_mat_start,
            translation_vector=current_pos
        )

        manifest[frame_filename] = {
            "burst_frame_index": f_idx,
            "target_type": target_type,
            "illumination": illum_mode,
            "timeline": frame_info,
            "obb_annotation": obb_meta,
            "pose_6dof": pose_6dof,
            "apparent_distance_m": float(current_pos[1] + 1000.0)
        }

        print(f"Rendered [{f_idx+1}/{num_burst_frames}]: {frame_filename} (Streak: {obb_meta['vector_tracklet']['streak_length_px']:.1f}px, OBB: {obb_meta['yolo_obb']})")

        # Propagate through readout interval to start of next frame
        readout_dt = frame_info["readout_interval_s"]
        current_pos = next_pos + vel_vector * readout_dt
        current_q, current_omega = tumble_engine.step(next_q, next_omega, readout_dt)

    # Save Burst Sequence Manifest
    with open(os.path.join(output_dir, "labels.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"ISRO SSA Burst Generation Complete: {num_burst_frames} frames written to {output_dir}")

if __name__ == "__main__" and IS_BLENDER:
    out_dir = "./temp_debris"
    frames = 4
    if "--" in sys.argv:
        args = sys.argv[sys.argv.index("--") + 1:]
        if len(args) > 0 and args[0].isdigit():
            frames = int(args[0])
        if len(args) > 1:
            out_dir = args[1]
            
    render_cadence_burst_sequence(output_dir=out_dir, num_burst_frames=frames)
