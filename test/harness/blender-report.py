"""
Import a GLB into Blender and report what actually arrived.

Run headless:

    blender -b -P blender-report.py -- <input.glb> <output.json>

This is the acceptance gate the in-repo metrics cannot be: a file can be
byte-valid glTF, pass the Khronos validator, and still import as an unusable
pile. What matters here is what a DCC tool *sees* — how many objects land in the
outliner, whether meshes carry UV layers, whether the images unpack to real
pixels, and how big the thing is in scene units.
"""

import json
import sys
import traceback

import bpy


def scene_report():
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]

    total_verts = 0
    total_tris = 0
    with_uv = 0
    with_normals = 0
    with_color = 0
    with_material = 0

    lo = [float("inf")] * 3
    hi = [float("-inf")] * 3

    for obj in meshes:
        mesh = obj.data
        total_verts += len(mesh.vertices)
        mesh.calc_loop_triangles()
        total_tris += len(mesh.loop_triangles)

        if len(mesh.uv_layers) > 0:
            with_uv += 1
        if mesh.has_custom_normals or len(mesh.polygons) > 0:
            with_normals += 1
        if len(mesh.color_attributes) > 0:
            with_color += 1
        if any(slot.material for slot in obj.material_slots):
            with_material += 1

        # World-space bounds, so a node transform that puts geometry somewhere
        # absurd shows up here rather than hiding in local coordinates.
        for corner in obj.bound_box:
            world = obj.matrix_world @ __import__("mathutils").Vector(corner)
            for axis in range(3):
                lo[axis] = min(lo[axis], world[axis])
                hi[axis] = max(hi[axis], world[axis])

    images = []
    for image in bpy.data.images:
        if image.name == "Render Result":
            continue
        # `has_data` is the honest test: a broken or zero-byte texture still
        # appears in bpy.data.images with its declared size.
        images.append(
            {
                "name": image.name,
                "size": list(image.size),
                "channels": image.channels,
                "hasData": bool(image.has_data),
                "pixelCount": len(image.pixels) if image.has_data else 0,
            }
        )

    materials = []
    for material in bpy.data.materials:
        texture_nodes = 0
        if material.use_nodes and material.node_tree:
            texture_nodes = len(
                [n for n in material.node_tree.nodes if n.type == "TEX_IMAGE" and n.image]
            )
        materials.append({"name": material.name, "textureNodes": texture_nodes})

    extent = [
        round(hi[i] - lo[i], 4) if hi[i] > lo[i] else 0.0 for i in range(3)
    ]

    return {
        "objects": len(bpy.data.objects),
        "meshObjects": len(meshes),
        "emptyObjects": len([o for o in bpy.data.objects if o.type == "EMPTY"]),
        "vertices": total_verts,
        "triangles": total_tris,
        "meshesWithUV": with_uv,
        "meshesWithColor": with_color,
        "meshesWithMaterial": with_material,
        "materials": materials,
        "materialsWithTexture": len([m for m in materials if m["textureNodes"] > 0]),
        "images": images,
        "imagesWithData": len([i for i in images if i["hasData"]]),
        "extent": extent,
        # A capture whose objects all sit under one parent is navigable; a flat
        # dump of hundreds is not.
        "rootObjects": len([o for o in bpy.data.objects if o.parent is None]),
    }


def render_preview(path):
    """
    Render the imported scene from a framing camera.

    Numbers say a capture is structurally sound; they cannot say it looks like
    the model. A flat render with textures on is the cheapest way to see whether
    the thing that came out is the thing that was on screen.
    """
    import mathutils

    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        return None

    lo = mathutils.Vector((float("inf"),) * 3)
    hi = mathutils.Vector((float("-inf"),) * 3)
    for obj in meshes:
        for corner in obj.bound_box:
            world = obj.matrix_world @ mathutils.Vector(corner)
            for axis in range(3):
                lo[axis] = min(lo[axis], world[axis])
                hi[axis] = max(hi[axis], world[axis])

    center = (lo + hi) / 2
    radius = max((hi - lo).length / 2, 1e-4)

    camera_data = bpy.data.cameras.new("preview_camera")
    camera = bpy.data.objects.new("preview_camera", camera_data)
    bpy.context.scene.collection.objects.link(camera)
    bpy.context.scene.camera = camera

    # Three-quarter view from slightly above, pulled back to fit the bounds.
    direction = mathutils.Vector((0.9, -1.6, 0.75)).normalized()
    camera.location = center + direction * radius * 3.0
    camera.rotation_euler = (
        (center - camera.location).to_track_quat("-Z", "Y").to_euler()
    )

    light_data = bpy.data.lights.new("preview_light", type="SUN")
    light_data.energy = 4.0
    light = bpy.data.objects.new("preview_light", light_data)
    bpy.context.scene.collection.objects.link(light)
    light.rotation_euler = (0.9, 0.2, 0.6)

    scene = bpy.context.scene
    # The realtime engine has been renamed more than once across releases; take
    # whichever one this build actually offers.
    available = scene.render.bl_rna.properties["engine"].enum_items.keys()
    for candidate in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "BLENDER_WORKBENCH"):
        if candidate in available:
            scene.render.engine = candidate
            break
    scene.render.resolution_x = 720
    scene.render.resolution_y = 720
    scene.render.film_transparent = False
    scene.render.filepath = path
    scene.render.image_settings.file_format = "PNG"

    bpy.ops.render.render(write_still=True)
    return path


def main():
    argv = sys.argv
    if "--" not in argv:
        raise SystemExit("expected: blender -b -P blender-report.py -- <in.glb> <out.json>")
    argv = argv[argv.index("--") + 1 :]
    if len(argv) < 2:
        raise SystemExit("expected: <in.glb> <out.json> [preview.png]")

    source, destination = argv[0], argv[1]
    preview = argv[2] if len(argv) > 2 else None

    bpy.ops.wm.read_factory_settings(use_empty=True)

    report = {"file": source}
    try:
        bpy.ops.import_scene.gltf(filepath=source)
        report["imported"] = True
        report.update(scene_report())

        if preview:
            try:
                report["preview"] = render_preview(preview)
            except Exception as error:  # noqa: BLE001 - a failed render is not a failed import
                report["previewError"] = str(error)
    except Exception as error:  # noqa: BLE001 - the failure itself is the result
        report["imported"] = False
        report["error"] = str(error)
        report["traceback"] = traceback.format_exc()

    with open(destination, "w", encoding="utf8") as handle:
        json.dump(report, handle, indent="\t")

    print("blender-report:", json.dumps({k: v for k, v in report.items() if k != "images"}))


main()
