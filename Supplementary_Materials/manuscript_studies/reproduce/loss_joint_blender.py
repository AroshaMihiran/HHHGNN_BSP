"""Build the editable C2 load detail and project its outlines through the Blender camera.

From the paper directory:
blender -b --factory-startup --python reproduce/loss_joint_blender.py -- data/nov25_cases.zip figures/scaffold_scene reproduce/loss_joint_detail.json
The two reference force rows are in c2_loss_joint_forces.csv beside the case archive.
An optional --fem-dir path to the original layout_0202_lc3 tables verifies those rows.
"""
import argparse
import csv
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from mathutils.geometry import convex_hull_2d
import numpy as np


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("archive", type=Path)
parser.add_argument("scene_directory", type=Path)
parser.add_argument("projection", type=Path)
parser.add_argument("--fem-dir", type=Path)
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
case = "layout_0202_lc3"
with ZipFile(args.archive) as archive:
    with np.load(io.BytesIO(archive.read(case + ".npz")), allow_pickle=False) as data:
        xyz, ids = data["xyz"], list(data["joint_ids"])
        beam_ends, beam_ids = data["be"], list(data["beam_ids"])
        link_ends, link_ids = data["le"], list(data["link_ids"])
        diameters = data["d"]
        load_id, putlog_id = "J1242", "J72"
        load_index = ids.index(load_id)
        net_z = float(data["Sz_ref"][load_index])
        assert data["Sz_mask"][load_index] and abs(net_z + 2.004541) < 1e-6
        tie_index = ids.index(putlog_id)
        tie_z = float(data["Sz_ref"][tie_index])
        assert data["Sz_mask"][tie_index]
    loads = list(csv.DictReader(io.StringIO(archive.read("point_loads.csv").decode("utf-8-sig"))))
record, = [r for r in loads if r["layout"] == case and r["joint_id"] == load_id]
assert record["kind"] == "working" and float(record["magnitude_kN"]) == 2.0


def point(name):
    return Vector(xyz[ids.index(name)])


for name, ends in [("L422", {"J1242", "J518"}), ("L96", {"J532", "J72"})]:
    assert {ids[i] for i in link_ends[link_ids.index(name)]} == ends
    i, j = link_ends[link_ids.index(name)]
    np.testing.assert_allclose(xyz[i], xyz[j])
np.testing.assert_allclose(xyz[load_index], [3.1078, .8, 7.3471])
np.testing.assert_allclose(xyz[ids.index(putlog_id)], [4.3669, .8, 7.3471])
with args.archive.with_name("c2_loss_joint_forces.csv").open(encoding="utf8") as handle:
    forces = {row["Joint_ID"]: row for row in csv.DictReader(handle)}
assert set(forces) == {load_id, putlog_id}
load_fields = ["self_weight_kN", "working_load_kN", "impact_load_kN"]
reaction_fields = [f"React_F{k}_kN" for k in (1, 2, 3)]
flag_fields = ["has_putlog", "restrain_U1", "restrain_U2", "restrain_U3"]
for name, flags, net in [(load_id, (0, 0, 0, 0), net_z), (putlog_id, (1, 1, 1, 0), tie_z)]:
    row = forces[name]
    assert row["layout"] == case and row["Load_Case"] == "COMBO_SW_IL_WL"
    assert tuple(int(row[field]) for field in flag_fields) == flags
    applied_z = -sum(float(row[field]) for field in load_fields)
    np.testing.assert_allclose(applied_z + float(row["React_F3_kN"]), net, atol=1e-8)
reaction = [float(forces[putlog_id][key]) for key in reaction_fields]
assert reaction[0] < 0 and reaction[1] > 0 and reaction[2] == 0
if args.fem_dir:
    with (args.fem_dir / "Joint_coordinate_FEM.csv").open(encoding="utf-8-sig") as handle:
        joints = {row["Joint_ID"]: row for row in csv.DictReader(handle)}
    with (args.fem_dir / "Joint_results_FEM.csv").open(encoding="utf-8-sig") as handle:
        results = {r["Joint_ID"]: r for r in csv.DictReader(handle)
                   if r["Joint_ID"] in forces and r["Load_Case"] == "COMBO_SW_IL_WL"}
    for name in forces:
        for field in flag_fields + load_fields:
            assert joints[name][field] == forces[name][field]
        for field in reaction_fields:
            assert results[name][field] == forces[name][field]

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.filepaths.save_version = 0
scene = bpy.context.scene
scene.unit_settings.system = "METRIC"
scene.render.engine = "BLENDER_WORKBENCH"
scene.display.shading.light = "STUDIO"
scene.display.shading.color_type = "MATERIAL"
scene.display.shading.show_shadows = False
scene.display.shading.show_object_outline = True
scene.render.film_transparent = True
scene.render.resolution_x = 1000
scene.render.resolution_y = 410
scene.render.resolution_percentage = 100
scene["Source"] = case + " / nov25_cases.zip"
scene["Scope"] = "Selected local members. Cylinder lengths are cropped. Ledger drawn at mean diameter."
scene["Loaded_joint"] = "J1242, free transom offset, 2 kN downward point load"
scene["Putlog_joint"] = "J72, on back standard B4, restrained in X and Y, free in Z"
scene["Putlog_geometry"] = "Schematic +Y wall tie. In the FEM this connection is represented by nodal restraints."
scene["Putlog_reaction_kN"] = reaction
scene["Putlog_net_vertical_force_kN"] = tie_z

surface = bpy.data.materials.new("Graphite on paper")
surface.diffuse_color = (.81, .81, .80, 1)
objects = []


def cylinder(name, start, end, diameter_m, sources):
    axis = end - start
    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=diameter_m / 2,
                                        depth=axis.length, location=(start + end) / 2)
    obj = bpy.context.object
    obj.name = name
    obj.rotation_euler = axis.to_track_quat("Z", "Y").to_euler()
    obj.data.materials.append(surface)
    obj["Source_elements"] = ", ".join(sources)
    obj["Diameter_m"] = diameter_m
    objects.append(obj)
    return obj


ledger_ids = [f"M{i}" for i in range(871, 878)]
ledger_indices = [beam_ids.index(name) for name in ledger_ids]
for left, right in zip(ledger_indices, ledger_indices[1:]):
    assert beam_ends[left, 1] == beam_ends[right, 0]
ledger_start = point("J820")
ledger_end = point("J532").lerp(point("J830"), .85)
ledger_d = float(np.mean(diameters[ledger_indices])) / 1000
load = point(load_id)
putlog = point(putlog_id)
# The scaffold generator places the building beyond the rear face (+Y).
# Use its 0.55 m display length. No separate tie beam is solved in the FEM.
tie_tip = putlog + Vector((0, .55, 0))
strut = cylinder("Transverse horizontal putlog (+Y)", putlog, tie_tip, .052,
                 ["J72 X,Y restraints (schematic physical strut)"])
strut["Illustrative_dimensions"] = True
assert tie_tip.y > putlog.y and tie_tip.z == putlog.z and tie_tip.x == putlog.x
# Two cropped neighbouring finite beam elements share this standard joint.
std_d = float(np.mean([diameters[beam_ids.index(name)] for name in ["M177", "M178"]])) / 1000
dz = Vector((0, 0, .175))
cylinder("Putlog-connected standard", putlog - dz, putlog + dz, std_d, ["M177", "M178"])
cylinder("Ledger B5", ledger_start, ledger_end, ledger_d, ledger_ids)
assert {ids[i] for i in beam_ends[beam_ids.index("M1227")]} == {"J1241", "J1242"}
cylinder("Loaded transom end", load.lerp(point("J1241"), .58), load,
         float(diameters[beam_ids.index("M1227")]) / 1000, ["M1227"])
for name, pos in [(load_id, load), (putlog_id, putlog)]:
    marker = bpy.data.objects.new(name, None)
    scene.collection.objects.link(marker)
    marker.empty_display_size = .04
    marker.location = pos

camera_data = bpy.data.cameras.new("Detail projection")
camera = bpy.data.objects.new("Orthographic drafting view", camera_data)
scene.collection.objects.link(camera)
scene.camera = camera
centre = (ledger_start + ledger_end) / 2
camera.location = centre + Vector((2.3, -6.4, 3.25))
camera.rotation_euler = (centre - camera.location).to_track_quat("-Z", "Y").to_euler()
camera_data.type = "ORTHO"
camera_data.ortho_scale = 1.91
bpy.context.view_layer.update()


def project(position):
    uv = world_to_camera_view(scene, camera, position)
    return [round(uv.x, 6), round(1 - uv.y, 6)]


paths = []
for obj in objects:
    pts = [Vector(project(obj.matrix_world @ v.co)) for v in obj.data.vertices]
    hull = [list(pts[i]) for i in convex_hull_2d(pts)]
    assert all(-.00001 <= v <= 1.00001 for xy in hull for v in xy), obj.name
    paths.append({"name": obj.name, "outline": [[round(x, 6), round(y, 6)] for x, y in hull]})
result = {"case": case, "width": 100, "height": 41, "origin": "top left",
          "objects": paths, "load": project(load), "putlog": project(putlog),
          "putlog_tip": project(tie_tip), "putlog_axis_global": [0, 1, 0],
          "reaction_direction": project(putlog + .42 * Vector(reaction).normalized()),
          "reaction_kN": reaction, "putlog_net_z_kN": tie_z,
          "load_id": load_id, "putlog_id": putlog_id, "working_kN": 2.0, "net_z_kN": net_z}
args.scene_directory.mkdir(parents=True, exist_ok=True)
args.projection.parent.mkdir(parents=True, exist_ok=True)
args.projection.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
for area in bpy.context.screen.areas:
    if area.type == "VIEW_3D":
        area.spaces.active.region_3d.view_perspective = "CAMERA"
bpy.ops.object.select_all(action="DESELECT")
bpy.ops.wm.save_as_mainfile(filepath=str((args.scene_directory / "loss_joint_C2.blend").resolve()),
                            compress=True)
print("Blender", bpy.app.version_string, "C2 free load", result["load"], "putlog", result["putlog"])
