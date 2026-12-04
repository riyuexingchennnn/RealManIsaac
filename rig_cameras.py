"""Fixed head and Link6 wrist cameras shared by sorting and cooperation."""
from pxr import Gf, UsdGeom
from camera_profiles import HEAD_POSITION, HEAD_TARGET


def attach_rig(stage, flange_paths, head_size, wrist_size, *, capture=True):
    import omni.replicator.core as rep
    # USD camera looks down -Z. Wrist transforms are local to the physical Link6.
    cameras = [("/World/Head", HEAD_POSITION, HEAD_TARGET, (0, 0, 1), head_size, 21)]
    for side in ("left", "right"):
        cameras.append((flange_paths[side] + "/Wrist", (0, .075, -.018),
                        (0, 0, .138), (0, -1, 0), wrist_size, 15))
    feeds = []
    for path, pos, look, up, size, focal in cameras:
        cam = UsdGeom.Camera.Define(stage, path)
        cam.CreateFocalLengthAttr(focal)
        cam.CreateClippingRangeAttr(Gf.Vec2f(.008, 10))
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*pos), Gf.Vec3d(*look), Gf.Vec3d(*up))
        cam.AddTransformOp().Set(view.GetInverse())
        if not capture:
            continue
        product = rep.create.render_product(path, size)
        annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        annotator.attach(product)
        feeds.append((annotator, product))
    return feeds
