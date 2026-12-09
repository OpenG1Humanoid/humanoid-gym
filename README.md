# humanoid-gym

Gymnasium + MuJoCo environments for the **Open G1**: a 3D-printed humanoid with the shape and
kinematics of the Unitree G1, built on printed leg actuators and hobby-servo arms.
Hardware lives in [open3dhumanoid/humanoid](https://github.com/open3dhumanoid/humanoid).
It also has the **G1 micro**, the 45 cm micro-servo version ([OpenG1Humanoid/G1_micro](https://github.com/OpenG1Humanoid/G1_micro)).

There are three models:
- `open_g1.xml`: the full robot, with floating base, legs, waist, torso, head and arms.
- `open_g1_upper.xml`: the **upper body only**. The torso is fixed to the world and carries the head and both 7-DoF arms.
- `g1_micro.xml`: the **G1 micro**, the G1 shrunk to 0.35 with 21 micro servos. See [G1 micro](#g1-micro).

The full Open G1 model uses the G1 joint positions, axes and ranges, with every part swapped for the printed robot:

| Part | Change from the G1 model |
|---|---|
| Torso | The **framed torso**: 2020 aluminium frame with printed panels, trays and shoulder blocks (`og1_torso_frame.STL`, from `STL/torso_frame`). It has the G1 rev 1.0 outside shape (shoulders at z = 0.24778 m), so collisions use the rev 1.0 shell. Mass 2.03 kg: frame, panels, 2 shoulder servos and fasteners, no electronics. |
| Arms | 7-DoF on hobby servos in screw-in cartridges, from `STL/arms`. Each arm body's mesh (`og1_{side}_{link}.STL`) is the printed G1 link plus the actuator parts that ride on it: cartridge, cap, horn plate, idler pin. Masses and inertias come from those parts plus servos and bearings (`tools/arms/build_sim_arms.py`). The servo joints use **position actuators** with servo torque limits and armature, damping and friction values. |
| Joint ranges | The G1 range clipped to the servo's travel, centred on the middle of the G1 range. Fit each servo horn at that centre angle. |
| Head | The printed dome head (`head.scad`) with a RealSense D455, as `open_g1_dome_head.STL`. It is a fixed `head_link` body with its own mass (0.61 kg: printed parts, D455 and 2 brow servos) and a `head_d455` camera at the camera glass. |
| Hand | The rubber hand, fixed to the wrist yaw link (`*_rubber_hand_open3d.STL`). |
| Legs | The printed hip pitch, hip roll, hip yaw (thigh) and knee (shin) links from `STL/legs`, with the right leg mirrored. The hip roll link and thigh are the `_yaw` versions, with the hip yaw 6512 in the bottom of the hip roll link. Masses and inertias come from the parts plus their 6512 actuators. |
| Pelvis | The two printed pelvis halves, the waist stator carrier and three 6512s: the two hip pitch actuators and the waist actuator. |
| Waist | **Yaw only**, as on the 23-DoF G1. One 6512 drives `waist_yaw_joint` about the pelvis z axis. The printed waist yaw link carries the torso. There is no waist roll or pitch. |
| Leg actuators | The hip, knee and waist joints are 6512 cycloidal actuators (the Berkeley Humanoid Lite design) under torque control, limited to ±23.1 N·m. See [Actuators](#actuators). |
| Ankles | G1-style parallel ankle. Two 6512s in each shin (`*_ankle_A` upper, `*_ankle_B` lower) drive pitch and roll through cranks and push rods. Each pair is modelled as two fixed tendons. The crank angle is J·[pitch, roll], with J = [[0.85, 0.86], [−0.85, 0.85]], linearised from the exact linkage. So a motor torque reaches the ankle joints as Jᵀτ: up to about 39 N·m in pitch or roll. The motor armature and losses are reflected onto the ankle joints. The foot is the printed G1 foot with the rod ears, using the G1 contact spheres. |
| Not designed yet | The ankle pitch link (the cross) keeps the G1 mass. |

## Install

```bash
git clone https://github.com/open3dhumanoid/humanoid-gym
cd humanoid-gym
pip install -e .
```

### Meshes
Every mesh both models need is in `src/openG1/assets/mesh/`, so **nothing needs downloading**:
- The printed parts are the `og1_*.STL` files. That includes the 14 arm bodies (`og1_left_shoulder_pitch_link.STL` and so on), each the link with its actuator parts.
- The head and hands are the files carried over from the arm work.
- The ankle crosses are the 2 Unitree G1 ankle pitch link meshes (BSD-3).

`python -m openG1.meshes` still works if you delete a Unitree file and need to fetch it again.

### Head camera
Both models have a `head_d455` camera at the D455 glass, looking forward (58° vertical field of view):

```python
import mujoco
r = mujoco.Renderer(env.unwrapped.model, 480, 848)
r.update_scene(env.unwrapped.data, camera="head_d455"); rgb = r.render()
```

### Rebuilding the meshes from the hardware repo
The sim meshes and masses are made from the hardware STLs (`open3dhumanoid/humanoid`, folder `STL/`), then the two models are written from them:

```bash
python tools/arms/build_sim_arms.py /path/to/humanoid/STL   # arm bodies  -> og1_{side}_{link}.STL, tools/arm_mass.json
python tools/legs/build_sim_legs.py /path/to/humanoid/STL   # legs, pelvis, waist, torso -> og1_*.STL, tools/legs_mass.json
python tools/make_mjcf.py /path/to/unitree_mujoco/unitree_robots/g1/g1_29dof.xml   # writes both XMLs
```

`build_sim_arms.py` reads where each part sits from `STL/arms/arm_assembly.scad`, so it follows the hardware automatically. The servo, bearing and fastener masses are constants at the top of the script; weigh your parts and edit them.

## Quick start

```python
import gymnasium as gym
import openG1                      # registers the environments

env = gym.make("OpenG1-Stand-v0", render_mode="human")   # or "G1Micro-Stand-v0" for the G1 micro
obs, info = env.reset(seed=0)
for _ in range(1000):
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    if terminated or truncated:
        obs, info = env.reset()
```

To check a model loads and see it in the MuJoCo viewer:

```bash
python examples/check_model.py          # full robot
python examples/check_model.py upper    # upper body only
python examples/check_model.py micro    # G1 micro
```

To run the upper body with random actions:

```bash
python examples/upper_body_reach.py
```

## Environments

| ID | Task | Action | Observation |
|---|---|---|---|
| `OpenG1-Stand-v0` | Stay upright | 27 values in [-1, 1], scaled to each actuator's `ctrlrange` (torque for legs and waist, target angle for arm servos) | `qpos[2:]` + `qvel` |
| `OpenG1UpperBody-Reach-v0` | Upper body only: touch a random target with each hand (green = left, red = right) | 14 servo targets in [-1, 1] | `qpos`, `qvel`, hand positions, target positions, target − hand |
| `G1Micro-Stand-v0` | G1 micro: stay upright | 21 servo targets in [-1, 1], scaled to each actuator's `ctrlrange` (joint angles; crank angles for the 4 ankle servos) | `qpos[2:]` + `qvel` |

**Stand:** the reward is a healthy bonus, plus how upright the torso is, minus a control cost. An
episode ends when the pelvis height leaves 0.45–1.2 m (0.16–0.42 m for the G1 micro, which stands at 0.277 m).

**Reach:**
- **Reward:** minus the sum of both hand-to-target distances, minus small control and action-rate costs.
- **Success:** `info["is_success"]` is true when both hands are within 3 cm of their targets.
- **Targets:** each is sampled in front of its shoulder, at x 0.18–0.40 m and z 0.85–1.25 m.
- **Episodes:** 500 steps.

Both environments run control at 50 Hz (timestep 0.002 s × frame skip 10).

## Actuators

| Joint(s) | Actuator | Torque limit | Travel used |
|---|---|---|---|
| Shoulder pitch, shoulder roll, elbow | Standard 40×20, DS3235 (270° version) | 3.43 N·m | 270° |
| Shoulder yaw | 23×12 metal-gear micro, ≥ 5 kg·cm (`MICRO5`) | 0.49 N·m | 180° |
| Wrist roll, pitch, yaw | 23×12 micro, TowerPro MG92B / MG90S | 0.343 N·m | 160° |
| Hips, knees, waist yaw | 6512 cycloidal (M6C12 150KV, 15:1) | 23.1 N·m peak | G1 ranges |
| Ankles (2 per leg, via linkage) | 6512 cycloidal | 23.1 N·m per motor, ~39 N·m at the ankle | G1 ranges |

Hobby servos run their own position loop, so they are modelled as `<position>` actuators.
`kp` is set so the servo reaches full torque at about 6° of error. The armature, damping and
friction values are estimates for geared hobby servos; tune them against your hardware.

The 6512s are `<motor>` actuators (torque control, as on the real B-G431B-ESC1 drivers).
Their values are set in `LEG_ACT` at the top of `tools/make_mjcf.py`:

| Value | Setting | Source |
|---|---|---|
| Peak torque | 23.1 N·m | MAD M6C12 peak 1.71 N·m × 15 × 0.9 efficiency |
| Armature | 0.02 kg·m² | Rotor about 9e-5 kg·m² × 15². Estimate. |
| Damping | 0.1 N·m·s/rad | Estimate. |
| Friction loss | 0.3 N·m | Estimate. |

All four are estimates or derived values, so identify them on a real actuator and edit `LEG_ACT`.

The 6512 is a lot weaker than the G1's 88–139 N·m joints. Before training, check that your
policy can hold a crouch: the knee torque in a deep squat is what usually runs out first.

MuJoCo motors have no speed limit. The motor is 150 KV at 24 V, about 25 rad/s at the joint with
no load, so add a speed penalty or limit if your policy needs one.

## G1 micro

`g1_micro.xml` is the G1 micro from [OpenG1Humanoid/G1_micro](https://github.com/OpenG1Humanoid/G1_micro):
the Unitree G1 parts scaled to 0.35 (about 45 cm) and edited for 23 × 12 mm micro servos, with the dome head.

![G1 micro in MuJoCo](docs/g1_micro_sim.png)

| Part | In the model |
|---|---|
| Bodies | Each body is that part's printed pieces (body + lids) from `G1_micro/STL/assembly`, as `g1m_*.STL`. The forearm and hand are one body (`*_elbow_link`): there are no wrist joints. The head is a fixed `head_link`. |
| Kinematics | The G1 rev 1.0 URDF scaled by 0.35, with the micro's stretches: pelvis 5 mm wider each side, shoulder block 27 mm longer, upper arm 13 mm longer. Joint names, zero pose and signs are the G1's, so G1 / G1_tele poses map one-to-one. The elbow's 0 is the G1's 0, a 90° bend. |
| Servos | 21 position actuators. MG92B (0.343 N·m) on the hips, knees, ankle cranks, waist and shoulder pitch; MG90S (0.216 N·m) on shoulder roll, shoulder yaw and elbow. `kp` reaches full torque at about 6° of error, as for the Open G1 arms. |
| Ankles | The real linkage, not a linear map. Two crank servos in each calf (`*_ankle_A`: upper, 86 mm rod; `*_ankle_B`: lower, 41 mm rod) turn their horns; each rod is a spatial tendon held at its length, pushing a stud 8 mm behind the ankle on the heel. The ankle pitch and roll joints are passive. The ankle actuators command **crank angles**. Near zero, crank ≈ J·[pitch, roll] with J = [[−0.89, −1.44], [0.89, −1.00]] on the left (pitch column flipped on the right), but that linear map is off by up to 12° at the ends of the ankle range, so the model uses the exact linkage. |
| Masses | Printed pieces with G1_micro's rule (PLA, 0.8 mm skin, 15 % infill), plus each servo as a box in its pocket, plus the torso electronics (PCA9685, Pro Mini, MPU-6050, 2S 300 mAh LiPo, UBEC) where `report/torso_bay.json` puts them. Total 0.78 kg. |
| IMU | `imu_in_torso` site at the MPU-6050 on the inside of the front cover, with a gyro and an accelerometer. |
| Contacts | Every body collides with its convex hull; the feet use the G1 contact spheres (scaled). |
| Sites | `left_hand` / `right_hand` at the palms, for reaching tasks. |

### Joint ranges
Each joint's range is the micro's part range (`G1_micro/generator/g1build.py`), clipped to what the servo
can reach. G1_micro fits every horn with the joint at 0, so a 180° servo reaches ±90° around 0:

| Joint | Parts allow (left) | In the model (left) |
|---|---|---|
| Hip pitch | −130 … 90 | −90 … 90 |
| Hip roll | −25 … 90 | −25 … 90 |
| Hip yaw | −90 … 90 | −90 … 90 |
| Knee | −5 … 140 | **−5 … 90** |
| Ankle pitch / roll (passive) | −45 … 30 / ±15 | −45 … 30 / ±15 |
| Waist yaw | −90 … 90 | −90 … 90 |
| Shoulder pitch | −175 … 120 | **−90 … 90** |
| Shoulder roll | −20 … 120 | −20 … 90 |
| Shoulder yaw | −120 … 120 | −90 … 90 |
| Elbow | −45 … 120 (printed forearms touch below −45, see `REPRINT.md`) | −45 … 90 |

The knee, hip pitch and shoulder pitch lose the most. If you fit a horn at another angle, set it in
`HORN_ZERO` at the top of `tools/micro/build_sim_micro.py` (for example the knee at 45 reaches −5 … 135)
and rewrite the model with `--xml`. The right side is the mirror (hip and shoulder roll ranges flip).

The servo values (`SERVO` in the builder: torque, travel, mass, armature, damping, friction) are
datasheet figures and estimates. Measure your servos and edit them.

At the zero pose the knees hold about 8 % of an MG92B's stall torque. G1_micro's README warns that
bent-knee walking will overheat the knee servos (a 20° single-leg bend is near stall), so reward
straight-knee gaits.

### Rebuilding the G1 micro model
The builder reads the G1_micro repo. Its kinematics come from `G1_micro/generator/g1.py`, which
reads the Unitree G1 URDF:

```bash
git clone https://github.com/OpenG1Humanoid/G1_micro
# the G1 description (only robots/g1_description is needed)
git clone --depth 1 --filter=blob:none --sparse https://github.com/unitreerobotics/unitree_ros
git -C unitree_ros sparse-checkout set robots/g1_description
# the ankle layout comes from G1_micro/generator/g1build.py, which needs its C++ helpers
(cd G1_micro/generator && g++ -O2 -o voxelize voxelize.cpp && g++ -O2 -o dist dist.cpp)

python tools/micro/build_sim_micro.py G1_micro --g1 unitree_ros/robots/g1_description
python tools/check_model.py src/openG1/assets/g1_micro.xml
```

It writes the `g1m_*.STL` meshes, `tools/micro_mass.json` and `g1_micro.xml`. If `g1build.py` can't
be imported, the builder reuses the ankle layout already in `tools/micro_mass.json`. After editing
`SERVO`, `RANGE` or `HORN_ZERO`, rewrite only the XML:

```bash
python tools/micro/build_sim_micro.py --xml
```

The builder also finds the contact pairs to skip: pairs whose hulls overlap at the zero pose, and
neighbouring pairs whose hulls touch while a joint between them moves. G1_micro's generator already
checked that the real parts clear through those ranges.

## Layout

```
src/openG1/
  __init__.py               # registers OpenG1-Stand-v0, exposes MODEL_XML
  envs/open_g1_env.py       # full robot: OpenG1-Stand-v0
  envs/upper_body_env.py    # upper body: OpenG1UpperBody-Reach-v0
  envs/g1_micro_env.py      # G1 micro: G1Micro-Stand-v0
  meshes.py                 # check / re-fetch the Unitree ankle-cross meshes (python -m openG1.meshes)
  assets/open_g1.xml        # full robot MJCF
  assets/open_g1_upper.xml  # upper-body MJCF
  assets/g1_micro.xml       # G1 micro MJCF (written by tools/micro/build_sim_micro.py)
  assets/mesh/              # all STL meshes (og1_* = printed legs/pelvis/waist/torso, g1m_* = G1 micro, in metres)
tools/
  make_mjcf.py              # regenerates open_g1.xml and open_g1_upper.xml
  legs/build_sim_legs.py    # hardware STL/ -> og1_*.STL sim meshes + legs_mass.json
  legs_mass.json            # leg / pelvis / waist masses, COMs, inertias, actuator placements
  check_model.py            # static checks without MuJoCo: foot height, mass, hull overlaps
  mass_properties.json      # printed-link masses / COMs / inertias
  head_mass.json            # dome head mass / COM / inertia
  head/export_head.py       # head.scad -> open_g1_dome_head.STL + head_mass.json
  micro/build_sim_micro.py  # G1_micro repo -> g1m_*.STL + micro_mass.json + g1_micro.xml
  micro_mass.json           # G1 micro kinematics, masses, servo layout, ankle linkage
examples/
  check_model.py            # load + summary + viewer
  random_policy.py          # random actions, full robot (add `micro` for the G1 micro)
  upper_body_reach.py       # random actions, upper-body reach
```

## Regenerating the model
`open_g1.xml` and `open_g1_upper.xml` are both generated by `tools/make_mjcf.py`. Its inputs:
- `tools/mass_properties.json`: torso and arms.
- `tools/legs_mass.json`: legs, pelvis and waist.
- `tools/head_mass.json`: head.
- Unitree's `g1_29dof_with_hand.xml`: joint positions, axes and ranges, the ankle crosses and foot contact spheres.

After you change a printed leg, pelvis, waist or torso part in the hardware repo, rebuild:

```bash
python tools/legs/build_sim_legs.py path/to/humanoid/STL     # meshes + legs_mass.json
python tools/make_mjcf.py path/to/g1_29dof.xml
python tools/check_model.py                                   # foot height, mass, overlaps
```

`build_sim_legs.py` cuts each sim mesh to 60k faces or fewer with vertex clustering, well under
MuJoCo's 200k limit. It gets masses by integrating the closed STLs.

Edit the `SERVO` table in the script to change the torque, travel or armature values.
Regenerate after you change servos, print density or parts.

The head mesh comes from `head.scad`. After you edit the head, copy the changed parameters into the
top of `tools/head/head_sdf.py` and run:

```bash
python tools/head/export_head.py --stock path/to/unitree/head_link.STL
python tools/make_mjcf.py path/to/g1_29dof.xml
```

Mass assumptions:
- **Print density:** PLA at about 45% solid, i.e. 0.56 g/cm³.
- **Arm servos and bearings:** standard 40×20 servo 65 g, 23×12 micro 14 g, 6803 bearing 8 g, 6805 bearing 20 g, plus 4 g of inserts and screws per joint (`SERVO_G`, `BEARING_G`, `FASTENER_G` in `tools/arms/build_sim_arms.py`). The rubber hand counts in the wrist yaw link.
- **Head:** D455 116 g (datasheet), SG90 9 g each.
- **6512 actuator:** 0.42 kg. That is the printed housing at 0.56 g/cm³, the 257 g M6C12 motor, and 120 g for the cycloid discs, bearings, encoder, driver and screws (`ACT_EXTRA_G`, an estimate; weigh one and edit it).
- **Leg links:**

  | Link | Mass | Includes |
  |---|---|---|
  | Pelvis | 1.71 kg | 3 actuators |
  | Hip pitch | 0.59 kg | Roll actuator |
  | Hip roll | 0.77 kg | Hip yaw actuator |
  | Thigh | 1.05 kg | Knee actuator |
  | Shin | 1.15 kg | 2 ankle actuators + cranks |
  | Foot | 0.17 kg | Printed foot (G1: 0.61 kg) |
  | Waist yaw link | 0.14 kg | |

- **Arm links (each side):**

  | Link | Mass | Includes |
  |---|---|---|
  | Shoulder pitch | 0.20 kg | Shoulder roll servo (standard) |
  | Shoulder roll | 0.12 kg | Shoulder yaw servo (micro) |
  | Upper arm | 0.27 kg | Elbow servo (standard) |
  | Forearm | 0.14 kg | Wrist roll servo (micro) |
  | Wrist roll | 0.02 kg | |
  | Wrist pitch | 0.15 kg | Wrist pitch and yaw servos (micro) |
  | Wrist yaw + hand | 0.11 kg | Rubber hand |

  The whole robot is 14.1 kg.
- **Torso:** the framed torso is about 2.03 kg (1.05 kg printed at 1.1 g/cm³ for its 3–4 mm walls, 0.61 kg of 2020, servos, fasteners). Add your compute board, drivers and wiring to its inertial in `tools/mass_properties.json`.

## Troubleshooting
**`GLib-GIO-ERROR ... does not contain a key named 'antialiasing'`, then `Aborted (core dumped)`**
when the viewer opens: VS Code installed as a snap leaks its own GTK/GLib settings into
everything it launches. `import openG1` cleans these variables, and the examples restart
themselves with a clean environment. In your own scripts, put this at the very top:

```python
from openG1._display_env import fix_snap_env
fix_snap_env(reexec=True)
```

Or run from a normal terminal, or install VS Code from the `.deb` instead of the snap.

## Credits
Kinematics, the arm/torso/head reference shapes and the foot meshes come from the Unitree G1 description
([unitree_ros](https://github.com/unitreerobotics/unitree_ros), BSD-3).
The G1 micro parts are from [OpenG1Humanoid/G1_micro](https://github.com/OpenG1Humanoid/G1_micro).
The 6512 actuator is the Berkeley Humanoid Lite design
([HybridRobotics/Berkeley-Humanoid-Lite](https://github.com/HybridRobotics/Berkeley-Humanoid-Lite)).
