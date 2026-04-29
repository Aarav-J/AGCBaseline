"""
HCRA interactive CLI.

Run in a separate terminal while sim.py is running:
    python3 /home/mihir/Data/hcra/cli.py

Commands:
    uav go 50 30          -> go_to_position uav x=50 y=30
    ugv go 10 5           -> go_to_position ugv x=10 y=5
    uav goal              -> is_at_goal uav
    ugv goal              -> is_at_goal ugv
    uav pose              -> get_pose uav
    ugv pose              -> get_pose ugv
    uav vel               -> get_velocity uav
    ugv vel               -> get_velocity ugv
    uav stop              -> stop uav
    ugv stop              -> stop ugv
    uav gimbal 0 -30 0    -> set UAV gimbal pan=0 tilt=-30 roll=0 (degrees)
    uav gimbal            -> get current UAV gimbal angles
    uav cam               -> get camera frame shape (data omitted for brevity)
    ugv cam               -> get camera frame shape
    uav lidar             -> get LiDAR point cloud frame (prints point count)
    ugv lidar             -> get LiDAR point cloud frame
    status                -> get_status (both robots)
    obstacles 5 5 0 1.0   -> set_obstacles (repeatable: x y z r  x y z r ...)
    help                  -> show this
    quit / exit / q       -> exit

Note: cam/lidar commands send full data over ZMQ (can be large).
"""

import json
import sys

try:
    import zmq
except ImportError:
    print("pyzmq not installed. Run: pip install pyzmq")
    sys.exit(1)

PORT = 5556

ctx = zmq.Context()
sock = ctx.socket(zmq.REQ)
sock.connect(f"tcp://localhost:{PORT}")
print(f"Connected to sim on tcp://localhost:{PORT}")
print('Type "help" for commands.\n')


def send(msg: dict, fmt=None):
    """Send a command. If fmt is a callable it receives the result and returns a str to print."""
    sock.send_json(msg)
    resp = sock.recv_json()
    if not resp["ok"]:
        print(f"Error: {resp['error']}")
    elif resp["result"] is None:
        print("ok")
    elif fmt:
        print(fmt(resp["result"]))
    else:
        print(json.dumps(resp["result"], indent=2))


def parse(line: str):
    parts = line.strip().split()
    if not parts:
        return

    first = parts[0].lower()

    # status
    if first == "status":
        send({"cmd": "get_status"})
        return

    # help
    if first in ("help", "?"):
        print(__doc__)
        return

    # quit
    if first in ("quit", "exit", "q"):
        print("Bye.")
        sys.exit(0)

    # obstacles x y z r  [x y z r ...]
    if first == "obstacles":
        nums = [float(x) for x in parts[1:]]
        if len(nums) % 4 != 0:
            print("Usage: obstacles x y z r  [x y z r ...]")
            return
        obs = [([nums[i], nums[i+1], nums[i+2]], nums[i+3]) for i in range(0, len(nums), 4)]
        send({"cmd": "set_obstacles", "obstacles": obs})
        return

    # agent commands: uav/ugv <subcmd> [args...]
    if first in ("uav", "ugv") and len(parts) >= 2:
        agent = first
        sub = parts[1].lower()

        if sub == "go" and len(parts) == 4:
            send({"cmd": "go_to_position", "agent": agent,
                  "x": float(parts[2]), "y": float(parts[3])})
        elif sub == "goal":
            send({"cmd": "is_at_goal", "agent": agent})
        elif sub == "pose":
            send({"cmd": "get_pose", "agent": agent})
        elif sub == "vel":
            send({"cmd": "get_velocity", "agent": agent})
        elif sub == "stop":
            send({"cmd": "stop", "agent": agent})
        elif sub == "gimbal" and agent == "uav":
            if len(parts) == 2:
                send({"cmd": "get_gimbal"})
            elif len(parts) == 5:
                send({"cmd": "set_gimbal",
                      "pan":  float(parts[2]),
                      "tilt": float(parts[3]),
                      "roll": float(parts[4])})
            else:
                print("Usage: uav gimbal [pan tilt roll]  (degrees)")
        elif sub == "cam":
            def _cam_summary(data):
                if data is None:
                    return "No frame yet"
                # data is a nested list (H, W, 4)
                h = len(data)
                w = len(data[0]) if h else 0
                return f"Camera frame: {h}x{w} RGBA (data suppressed)"
            send({"cmd": "get_camera_frame", "agent": agent}, fmt=_cam_summary)
        elif sub == "lidar":
            def _lidar_summary(data):
                if data is None:
                    return "No LiDAR frame yet"
                # data is the annotator dict; find the point cloud array
                key = "IsaacExtractRTXSensorPointCloudNoAccumulator"
                if isinstance(data, dict) and key in data:
                    pts = data[key]
                    n = len(pts) if pts is not None else 0
                    return f"LiDAR frame: {n} points"
                return f"LiDAR frame keys: {list(data.keys()) if isinstance(data, dict) else type(data)}"
            send({"cmd": "get_lidar_frame", "agent": agent}, fmt=_lidar_summary)
        else:
            print(f"Unknown subcommand: {sub}. Type 'help'.")
        return

    print(f"Unknown command: {line.strip()!r}. Type 'help'.")


def main():
    while True:
        try:
            line = input("hcra> ")
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        try:
            parse(line)
        except (ValueError, IndexError) as e:
            print(f"Bad input: {e}")
        except zmq.ZMQError as e:
            print(f"Socket error: {e}. Is sim.py running?")


if __name__ == "__main__":
    main()
