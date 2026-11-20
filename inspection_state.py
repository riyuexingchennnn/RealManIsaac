"""Preserve a posed scene across timeline Stop, without live physics handles."""


class InspectionPose:
    def __init__(self, stage):
        from pxr import Gf, UsdGeom, UsdPhysics

        self.stage = stage
        self.transforms = {}
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI) and prim.IsA(UsdGeom.Xformable):
                xform = UsdGeom.Xformable(prim)
                self.transforms[str(prim.GetPath())] = (
                    Gf.Matrix4d(xform.GetLocalTransformation()), xform.GetResetXformStack())

    def restore(self):
        """Restore a static viewing pose while physics is not being advanced."""
        from pxr import UsdGeom

        for path, (matrix, reset_stack) in self.transforms.items():
            prim = self.stage.GetPrimAtPath(path)
            if not prim.IsValid():
                continue
            xform = UsdGeom.Xformable(prim)
            xform.MakeMatrixXform().Set(matrix)
            xform.SetResetXformStack(reset_stack)
