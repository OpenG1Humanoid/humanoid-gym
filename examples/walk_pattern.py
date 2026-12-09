"""Basic walking pattern for the Open G1: gait generator + leg IK + joint PD, no learning.

python examples/walk_pattern.py                         # walk at 0.2 m/s in the viewer
python examples/walk_pattern.py --speed 0.1             # slower
python examples/walk_pattern.py --params walk_params.json   # gains found by examples/tune_walk.py
python examples/walk_pattern.py --headless --seconds 20     # no window, print the result

The robot stands for 1 s, steps in place for 2 s, then ramps up to --speed over 3 s.
See src/openG1/gait.py for how the pattern is made.
"""
from openG1._display_env import fix_snap_env
fix_snap_env(reexec=True)   # must run before anything opens a window (VS Code snap fix)

import argparse
import time

from openG1.gait import GaitParams, make_env, rollout

ap = argparse.ArgumentParser()
ap.add_argument("--speed", type=float, default=0.2, help="target forward speed (m/s)")
ap.add_argument("--seconds", type=float, default=30.0)
ap.add_argument("--params", help="JSON from examples/tune_walk.py")
ap.add_argument("--headless", action="store_true")
args = ap.parse_args()

params = GaitParams.load(args.params) if args.params else GaitParams()
env = make_env()

if args.headless:
    print(rollout(env, params, args.speed, args.seconds))
else:
    import mujoco.viewer
    u = env.unwrapped
    env.reset()
    with mujoco.viewer.launch_passive(u.model, u.data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = u.model.body("pelvis").id
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 2.5, -15.0, 120.0
        state = {"wall0": time.perf_counter(), "step": 0, "last_print": -1.0}

        def on_step(env, ctrl):
            t = u.data.time
            state["step"] += 1
            if state["step"] % 10 == 0:                      # draw at 50 Hz, in real time
                viewer.sync()
                lag = t - (time.perf_counter() - state["wall0"])
                if lag > 0:
                    time.sleep(lag)
            if t - state["last_print"] >= 1.0:
                state["last_print"] = t
                print(f"t {t:5.1f} s   v_cmd {ctrl.v_cmd:4.2f}   x {u.data.qpos[0]:+6.2f} m   "
                      f"pelvis z {u.data.qpos[2]:.3f} m")
            return viewer.is_running()

        result = rollout(env, params, args.speed, args.seconds, on_step=on_step)
        print(result)
        if result["fell"]:
            print("Fell. Try a lower --speed, or run examples/tune_walk.py to fit the gait to the model.")
        while viewer.is_running():                           # keep the window open at the end
            viewer.sync()
            time.sleep(0.05)
env.close()
