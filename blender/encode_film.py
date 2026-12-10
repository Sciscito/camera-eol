"""Encode blender/out/film/f_*.jpg into blender/out/cell.mp4 (H.264) with Blender's own FFmpeg.

    blender -b -P blender/encode_film.py
Frames were rendered every 2nd plan frame (30 fps plan) -> played at 15 fps, same duration as the plan.
"""
from pathlib import Path

import bpy

OUT = Path(__file__).resolve().parent / "out"
files = sorted((OUT / "film").glob("f_*.jpg"))
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.sequence_editor_create()
strip = sc.sequence_editor.sequences.new_image("film", str(files[0]), 1, 1)
for f in files[1:]:
    strip.elements.append(f.name)
sc.frame_start, sc.frame_end = 1, len(files)
sc.render.fps = 15
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 1280, 720, 100
r = sc.render
r.image_settings.file_format = "FFMPEG"
r.ffmpeg.format = "MPEG4"
r.ffmpeg.codec = "H264"
r.ffmpeg.constant_rate_factor = "HIGH"
r.ffmpeg.ffmpeg_preset = "GOOD"
r.ffmpeg.gopsize = 15
r.filepath = str(OUT / "cell_tmp.mp4")
bpy.ops.render.render(animation=True)
tmp = OUT / "cell_tmp.mp4"
if tmp.exists():
    tmp.replace(OUT / "cell.mp4")
print("encoded", len(files), "frames")
