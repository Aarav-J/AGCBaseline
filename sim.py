"""
HCRA Isaac Sim entry point.

Loads:
  - Boston Dynamics Spot (UGV) at origin with forward-facing camera
  - Generic Quadcopter (UAV) at [0, 5, 25] with forward-facing camera
  - Grid environment

Then runs the simulation loop, stepping OrchestratorAPI each physics tick.

Usage:
    cd /home/mihir/Data/isaacsim
    ./python.sh /home/mihir/Data/hcra/sim.py

    # Headless:
    ./python.sh /home/mihir/Data/hcra/sim.py --headless
    ./python.sh /home/mihir/Data/hcra/sim.py --no-viewer   # skip camera windows

Demo sequence (overridable via --no-demo):
    UAV: go to (50, 0) then (50, 50) then (0, 50)
    UGV: go to (10, 0) then (20, 10) then (0, 0)
"""

import argparse
import sys

# ── Args must all be declared before parse_known_args ────────────────────────
parser = argparse.ArgumentParser(description="HCRA dual-robot simulation")
parser.add_argument("--headless", action="store_true", help="Run headless (no window)")
parser.add_argument("--no-demo", action="store_true", help="Skip built-in demo sequence")
parser.add_argument("--no-viewer", action="store_true", help="Disable live camera viewer")
parser.add_argument("--lidar", action="store_true", help="Enable rotating LiDAR on both robots")
parser.add_argument("--depth", action="store_true", help="Enable depth camera on both robots")
parser.add_argument("--test", action="store_true", help="Run for N steps then exit")
parser.add_argument("--test-steps", type=int, default=500)
args, _ = parser.parse_known_args()

# SimulationApp must be imported and instantiated before everything else
from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": args.headless})

# ── Imports that require a running kit ───────────────────────────────────────
import numpy as np
import carb
from isaacsim.core.api import World
from isaacsim.core.utils.prims import define_prim
from isaacsim.storage.native import get_assets_root_path
from pxr import Gf, UsdGeom, UsdShade, Sdf

# Add hcra to path so local imports work
sys.path.insert(0, "/home/mihir/Data/hcra")
from robots.uav import UAV
from robots.ugv import UGV
from api import OrchestratorAPI

# ── World setup ───────────────────────────────────────────────────────────────
world = World(stage_units_in_meters=1.0, physics_dt=1 / 200, rendering_dt=1 / 50)
assets_root_path = get_assets_root_path()

if assets_root_path is None:
    carb.log_error("Could not find Isaac Sim assets folder")
    simulation_app.close()
    sys.exit(1)

world.scene.add_default_ground_plane()

env_prim = define_prim("/World/Environment", "Xform")
env_prim.GetReferences().AddReference(
    assets_root_path + "/Isaac/Environments/Terrains/flat_plane.usd"#Outdoor/Rivermark/rivermark.usd"
)

# ── Daylight: add a strong dome light + a distant sun so ground-level cameras
# don't shoot into a black scene.  The flat_plane environment ships with very
# weak ambient lighting which makes the procedural church appear nearly black,
# and GDINO needs decent contrast to detect anything.
from pxr import UsdLux
_dome = UsdLux.DomeLight.Define(world.stage, "/World/Lights/Dome")
_dome.CreateIntensityAttr(400.0)            # ~mid-day overcast diffuse
_dome.CreateColorAttr(Gf.Vec3f(1.0, 0.98, 0.95))

_sun = UsdLux.DistantLight.Define(world.stage, "/World/Lights/Sun")
_sun.CreateIntensityAttr(800.0)             # primary directional, not blow-out
_sun.CreateAngleAttr(0.53)
_sun.CreateColorAttr(Gf.Vec3f(1.0, 0.97, 0.85))
# Aim the sun ~45° down from above, casting from the NE so the church facing
# the agents is well lit.
UsdGeom.Xformable(_sun).AddRotateXYZOp().Set(Gf.Vec3f(-45.0, 0.0, 30.0))

# ── Spawn a procedural "church" at (10, 10) ─────────────────────────────────
# We replaced the TSS_batch_0002 asset (a placeholder column that GDINO did not
# recognise) with a small church-shaped composite: a wide cuboid nave plus a
# narrow tall steeple on top.  Whitish stone material so vision models reliably
# label it building/church/tower.
stage = world.stage
_CHURCH_XY = Gf.Vec3d(10.0, 10.0, 0.0)
church_prim = define_prim("/World/Church", "Xform")
_church_xform = UsdGeom.Xformable(church_prim)
_church_xform.ClearXformOpOrder()
_church_xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(_CHURCH_XY)

# Nave (main body): 6m wide × 6m deep × 8m tall, centred on origin of /World/Church.
_nave = UsdGeom.Cube.Define(stage, "/World/Church/nave")
_nave.GetSizeAttr().Set(2.0)                       # default cube is 2m on a side
_nave_xform = UsdGeom.Xformable(_nave.GetPrim())
_nave_xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 4.0))   # half-height up
_nave_xform.AddScaleOp().Set(Gf.Vec3f(3.0, 3.0, 4.0))      # → 6×6×8 m

# Steeple: 1.5m × 1.5m × 6m tall, sits on top of the nave.
_steeple = UsdGeom.Cube.Define(stage, "/World/Church/steeple")
_steeple.GetSizeAttr().Set(2.0)
_steeple_xform = UsdGeom.Xformable(_steeple.GetPrim())
_steeple_xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 11.0))  # base sits at z=8
_steeple_xform.AddScaleOp().Set(Gf.Vec3f(0.75, 0.75, 3.0))    # → 1.5×1.5×6 m

# Off-white stone material (high-contrast against blue grid for VLM detection).
_mat = UsdShade.Material.Define(stage, "/World/Materials/StoneMat")
_shader = UsdShade.Shader.Define(stage, "/World/Materials/StoneMat/Shader")
_shader.CreateIdAttr("UsdPreviewSurface")
_shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.85, 0.82, 0.75))
_shader.CreateInput("roughness",    Sdf.ValueTypeNames.Float).Set(0.6)
_shader.CreateInput("metallic",     Sdf.ValueTypeNames.Float).Set(0.0)
_mat.CreateSurfaceOutput().ConnectToSource(_shader.ConnectableAPI(), "surface")
UsdShade.MaterialBindingAPI.Apply(church_prim).Bind(
    _mat, UsdShade.Tokens.strongerThanDescendants
)
print("[HCRA] Procedural church spawned at (10, 10, 0) — nave 6×6×8m, steeple 1.5×1.5×6m")
# ──────────────────────────────────────────────────────────────────────────────

# ── Spawn person near origin ───────────────────────────────────────────────────
person_prim = define_prim("/World/Person", "Xform")
person_prim.GetReferences().AddReference(
    assets_root_path + "/Isaac/People/Characters/F_Business_02/F_Business_02.usd"
)
_person_xformable = UsdGeom.Xformable(person_prim)
_person_xformable.ClearXformOpOrder()
_person_xformable.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(19.29, -14.93, 5.74))
_person_xformable.AddRotateXYZOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(86.25, 5.147, -77.36))
print("[HCRA] Person spawned at (19.29, -14.93, 5.74) rot (86.25, 5.147, -77.36) deg XYZ")
# ──────────────────────────────────────────────────────────────────────────────

# ── Robots (constructed before world.reset; NOT initialized yet) ──────────────
# Initialization (physics articulation + camera OmniGraph) must happen exactly
# once, inside the first physics callback, after physics has started running.
ugv = UGV(
    prim_path="/World/Spot",
    name="spot",
    position=np.array([0.0, 2.0, 3.75]), #6.75 for rivermark
    camera_resolution=(640, 480),
    camera_freq=30,
    enable_lidar=args.lidar,
    enable_depth=args.depth,
)

uav = UAV(
    prim_path="/World/UAV",
    name="uav",
    position=np.array([0.0, 5.0, 15.0]), #25
    camera_resolution=(640, 480),
    camera_freq=30,
    enable_lidar=args.lidar,
    enable_depth=args.depth,
)

world.reset()

# Set default viewport camera: 10 m above origin, angled down toward the scene
if not args.headless:
    from isaacsim.core.utils.viewports import set_camera_view
    set_camera_view(
        eye=np.array([0.0, -15.0, 10.0]),   # behind and above origin
        target=np.array([0.0, 0.0, 0.0]),   # looking at origin
    )

# ── Orchestrator API ──────────────────────────────────────────────────────────
api = OrchestratorAPI(uav=uav, ugv=ugv)

import command_server
# Register ground-truth world positions for the eval harness (matches the
# translate ops applied above so eval can score arrival without re-reading USD).
command_server.register_ground_truth("church", (10.0, 10.0, 0.0))
command_server.register_ground_truth("person", (19.29, -14.93, 5.74))
command_server.start(api, port=5556)

api.set_obstacles([
    ([10.0, 0.0, 0.0], 1.0),
    ([20.0, 5.0, 0.0], 1.5),
])

# ── Demo waypoint sequence ─────────────────────────────────────────────────────
_uav_waypoints = [(50.0, 0.0), (50.0, 50.0), (0.0, 50.0)]
_ugv_waypoints = [(10.0, 0.0), (20.0, 10.0), (0.0, 0.0)]
_uav_wp_idx = 0
_ugv_wp_idx = 0

# ── Physics callback ──────────────────────────────────────────────────────────
_first_step = True
_reset_needed = False
_step_count = 0


def on_physics_step(dt: float) -> None:
    global _first_step, _reset_needed, _uav_wp_idx, _ugv_wp_idx, _step_count

    if _reset_needed:
        world.reset(True)
        _reset_needed = False
        _first_step = True
        return

    if _first_step:
        # Initialize robots here — exactly once, after physics has started.
        # Calling initialize() before physics runs (e.g. right after world.reset()
        # in the main code) and then again here causes duplicate OmniGraph nodes
        # in the SyntheticData pipeline and a segfault in omni.syntheticdata.
        ugv.initialize()
        uav.initialize()
        _first_step = False

        if not args.no_demo:
            api.go_to_position("uav", *_uav_waypoints[0])
            api.go_to_position("ugv", *_ugv_waypoints[0])
            print(f"[HCRA] UAV → {_uav_waypoints[0]}")
            print(f"[HCRA] UGV → {_ugv_waypoints[0]}")
        return

    api.step(dt)

    if not args.no_demo:
        if api.is_at_goal("uav") and _uav_wp_idx < len(_uav_waypoints) - 1:
            _uav_wp_idx += 1
            api.go_to_position("uav", *_uav_waypoints[_uav_wp_idx])
            print(f"[HCRA] UAV → {_uav_waypoints[_uav_wp_idx]}")

        if api.is_at_goal("ugv") and _ugv_wp_idx < len(_ugv_waypoints) - 1:
            _ugv_wp_idx += 1
            api.go_to_position("ugv", *_ugv_waypoints[_ugv_wp_idx])
            print(f"[HCRA] UGV → {_ugv_waypoints[_ugv_wp_idx]}")

    _step_count += 1


world.add_physics_callback("hcra_step", callback_fn=on_physics_step)

# ── Camera viewer ─────────────────────────────────────────────────────────────
_viewer = None
if not args.no_viewer and not args.headless:
    try:
        from camera_viewer import CameraViewer
        _viewer = CameraViewer(api, fps=20)
    except Exception as e:
        print(f"[HCRA] Camera viewer unavailable: {e}")

# ── Main loop ─────────────────────────────────────────────────────────────────
print("[HCRA] Simulation running.")
print("[HCRA] api.go_to_position('uav'|'ugv', x, y)")
print("[HCRA] api.get_camera_frame('uav'|'ugv') -> RGBA (H,W,4)")
print("[HCRA] api.get_pose('uav'|'ugv')         -> (pos[3], quat[4])")
print("[HCRA] api.set_obstacles([...])")
print("[HCRA] api.get_status()")

while simulation_app.is_running():
    # Always render: the camera sensors require rendering to refresh their
    # buffers, even when running headless.  Setting render=False here makes
    # get_camera_frame() return stale/None data → perception silently no-ops.
    world.step(render=True)

    if _viewer:
        _viewer.update()

    if world.is_stopped():
        _reset_needed = True

    if args.test and _step_count >= args.test_steps:
        print(f"[HCRA] Test complete after {_step_count} steps.")
        status = api.get_status()
        print(f"[HCRA] UAV pos: {status['uav']['position']}")
        print(f"[HCRA] UGV pos: {status['ugv']['position']}")
        break

simulation_app.close()
