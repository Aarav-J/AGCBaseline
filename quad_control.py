"""
Quadcopter hover + arrow key control for Isaac Sim
===================================================
Run from: Window > Script Editor  (Ctrl+Enter to execute)

Steps:
  1. Load your scene with the Generic Quadcopter and press Play once briefly
     to let physics initialize, then pause.
  2. In the Stage panel, find your quadcopter's prim path and set QUAD_PRIM_PATH.
     Typical paths:
       /World/Quadcopter
       /World/Quadcopter/body
       /World/quadrotor
     Tip: select the quadcopter in the viewport, Stage panel shows the path.
  3. Set MASS_KG to match the quadcopter's mass (check the Physics > Rigid Body
     properties in the Property panel, or just tune until it hovers steadily).
  4. Run this script, then press Play.
  5. Click the viewport to make sure it has keyboard focus, then use arrow keys.

Controls:
  UP    arrow  -- move forward  (+X)
  DOWN  arrow  -- move backward (-X)
  LEFT  arrow  -- strafe left   (+Y)
  RIGHT arrow  -- strafe right  (-Y)

Re-running the script while the sim is playing will cleanly restart control.
"""

import builtins
import carb
import carb.input
import omni
import omni.appwindow

# ─── CONFIGURATION ─────────────────────────────────────────────────────────────

# Prim path of the quadcopter's rigid body in the Stage.
# If the root prim doesn't work, try appending /body or /base_link.
QUAD_PRIM_PATH = "/World/quadcopter"

# Physical parameters — tune MASS_KG until the quad hovers without drifting up/down.
MASS_KG       = 1.5   # kg
GRAVITY       = 9.81  # m/s^2

# Control forces (world frame, Z-up)
HOVER_THRUST  = MASS_KG * GRAVITY  # N — exact gravity cancel
MOVE_FORCE    = 5.0                # N — horizontal force for arrow keys

# ───────────────────────────────────────────────────────────────────────────────


# ── Acquire DC interface ───────────────────────────────────────────────────────
from omni.isaac.dynamic_control import _dynamic_control as dc_module
dc = dc_module.acquire_dynamic_control_interface()


# ── Clean up any previous run of this script ──────────────────────────────────
def _cleanup():
    prev = getattr(builtins, "_quad_ctrl", None)
    if prev is None:
        return
    try:
        input_iface, kb, kb_sub, phys_sub = prev
        input_iface.unsubscribe_to_keyboard_events(kb, kb_sub)
    except Exception as e:
        print(f"[QuadCtrl] cleanup kb: {e}")
    try:
        phys_sub.unsubscribe()
    except Exception as e:
        print(f"[QuadCtrl] cleanup phys: {e}")
    builtins._quad_ctrl = None

_cleanup()


# ── Keyboard state ─────────────────────────────────────────────────────────────
_keys: set = set()

def _on_key(event, *_):
    if event.type == carb.input.KeyboardEventType.KEY_PRESS:
        _keys.add(event.input)
    elif event.type == carb.input.KeyboardEventType.KEY_RELEASE:
        _keys.discard(event.input)
    return True  # don't consume the event


# ── Physics step callback ──────────────────────────────────────────────────────
def _find_rb():
    """Try the configured path, then common sub-prim names."""
    for path in (QUAD_PRIM_PATH,
                 QUAD_PRIM_PATH + "/body",
                 QUAD_PRIM_PATH + "/base_link",
                 QUAD_PRIM_PATH + "/chassis"):
        rb = dc.get_rigid_body(path)
        if rb != dc_module.INVALID_HANDLE:
            print(f"[QuadCtrl] Found rigid body at: {path}")
            return rb
    return dc_module.INVALID_HANDLE


_rb_cache = [dc_module.INVALID_HANDLE]  # mutable cell so closure can update it

def _physics_step(dt: float):
    # Cache the handle after first successful lookup
    if _rb_cache[0] == dc_module.INVALID_HANDLE:
        _rb_cache[0] = _find_rb()
    rb = _rb_cache[0]
    if rb == dc_module.INVALID_HANDLE:
        return

    dc.wake_up_rigid_body(rb)

    # World-frame forces (Isaac Sim default: Z is up)
    fz = HOVER_THRUST   # cancel gravity
    fx = 0.0            # forward / backward
    fy = 0.0            # left / right

    K = carb.input.KeyboardInput
    if K.UP    in _keys:  fx += MOVE_FORCE
    if K.DOWN  in _keys:  fx -= MOVE_FORCE
    if K.LEFT  in _keys:  fy += MOVE_FORCE
    if K.RIGHT in _keys:  fy -= MOVE_FORCE

    # Apply force at center of mass; False = world frame
    dc.apply_body_force(rb, [fx, fy, fz], [0.0, 0.0, 0.0], False)


# ── Subscribe ──────────────────────────────────────────────────────────────────
from omni.physx import get_physx_interface

_input_iface = carb.input.acquire_input_interface()
_keyboard    = omni.appwindow.get_default_app_window().get_keyboard()
_kb_sub      = _input_iface.subscribe_to_keyboard_events(_keyboard, _on_key)
_phys_sub    = get_physx_interface().subscribe_physics_step_events(_physics_step)

# Keep alive across script editor re-runs
builtins._quad_ctrl = (_input_iface, _keyboard, _kb_sub, _phys_sub)

print(f"[QuadCtrl] Ready.")
print(f"[QuadCtrl]   Prim path  : {QUAD_PRIM_PATH}")
print(f"[QuadCtrl]   Hover thrust: {HOVER_THRUST:.2f} N  (mass={MASS_KG} kg)")
print(f"[QuadCtrl]   Move force  : {MOVE_FORCE:.2f} N")
print(f"[QuadCtrl] Press Play, click viewport for keyboard focus, then use arrow keys.")
print(f"[QuadCtrl] Re-run script to reset / change config.")
