"""A basic walking pattern for the Open G1: no learning, just a gait generator and joint PD.

How it works
------------
1. **Gait generator.** Plans where each ankle should be in the pelvis frame, 50 times a second:
     * the pelvis sways sideways (a sine with period 2 x step_time) so the weight sits over
       the stance foot in the middle of each step;
     * the stance foot slides backwards at the commanded speed (so the body moves forwards);
     * the swing foot lifts on a sine arc and moves to a landing spot in front.
   The landing spot is corrected each tick from the measured pelvis velocity
   (Raibert-style foot placement), which is what keeps it from falling over.
2. **Leg IK.** A damped least-squares solver turns each ankle target (position + level foot)
   into the 6 leg joint angles, using MuJoCo's own forward kinematics.
3. **Joint PD at the physics rate (500 Hz).** The hips, knees and waist are torque motors, so the
   controller turns joint targets into torques. The ankle joint torques are mapped onto the two
   ankle motors through the linkage tendons (tau_joint = J^T f  ->  f = J^-T tau_joint).
   The stance hip also gets a torso-upright term from the pelvis IMU.
4. Arms are servos (position actuators), so they just get angle targets: a small counter-swing.

Every number in `GaitParams` is a starting guess for a 15 kg robot on 23 N.m actuators.
`examples/tune_walk.py` searches them in simulation and writes a JSON you can load.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields

import mujoco
import numpy as np

LEG_JOINTS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
SIDES = ("left", "right")
SIDE_SIGN = {"left": 1.0, "right": -1.0}


@dataclass
class GaitParams:
    # --- stepping pattern
    step_time: float = 0.55        # s per step (one foot)
    double_support: float = 0.20   # fraction of each step with both feet down
    swing_height: float = 0.045    # m, peak foot lift
    sway: float = 0.035            # m, peak sideways pelvis shift (over the stance foot)
    # --- stance (ankle position in the pelvis frame)
    leg_height: float = 0.70       # m, ankle below pelvis (0.757 with straight legs)
    foot_x: float = -0.025         # m, ankle forward of pelvis (CoM sits ~3 cm in front of the ankle)
    foot_y: float = 0.105          # m, ankle out from the centre line
    # --- balance feedback
    k_x: float = 0.20              # m per m/s: forward foot-placement gain
    k_y: float = 0.25              # m per m/s: sideways foot-placement gain
    max_dx: float = 0.10           # m, clip on forward correction
    max_dy: float = 0.06           # m, clip on sideways correction
    torso_kp: float = 60.0         # N.m/rad on the stance hip, keeps the pelvis level
    torso_kd: float = 4.0          # N.m.s/rad
    vel_filter: float = 0.15       # low-pass on measured pelvis velocity (0..1, per 50 Hz tick)
    # --- arms
    arm_swing: float = 2.0         # rad of shoulder pitch per m of foot separation
    # --- joint PD (N.m/rad, N.m.s/rad); ankles are in joint space, mapped onto the 2 motors
    kp: dict = field(default_factory=lambda: {"hip_pitch": 120.0, "hip_roll": 120.0, "hip_yaw": 60.0,
                                              "knee": 150.0, "ankle_pitch": 40.0, "ankle_roll": 30.0,
                                              "waist_yaw": 60.0})
    kd: dict = field(default_factory=lambda: {"hip_pitch": 3.0, "hip_roll": 3.0, "hip_yaw": 1.5,
                                              "knee": 4.0, "ankle_pitch": 1.0, "ankle_roll": 1.0,
                                              "waist_yaw": 2.0})
    plan_hz: float = 50.0          # gait generator + IK rate; PD runs every physics step

    def save(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


# ---------------------------------------------------------------------------- kinematics
def _rot_error(R, R_target):
    """Small-angle rotation error (axis * angle) taking R to R_target, both in the same frame."""
    return 0.5 * sum(np.cross(R[:, i], R_target[:, i]) for i in range(3))


class LegIK:
    """Damped least-squares IK for one 6-joint leg. `fk(q) -> (pos, R)` of the ankle roll link."""

    def __init__(self, fk, q_range, damping=1e-4, iters=15, tol=1e-6, fd=1e-5, max_step=0.2):
        self.fk, self.lo, self.hi = fk, q_range[:, 0], q_range[:, 1]
        self.max_step = max_step
        self.damping, self.iters, self.tol, self.fd = damping, iters, tol, fd

    def solve(self, p_target, R_target, q0):
        q = np.clip(np.array(q0, float), self.lo, self.hi)
        for _ in range(self.iters):
            p, R = self.fk(q)
            e = np.concatenate([p_target - p, _rot_error(R, R_target)])
            if e @ e < self.tol ** 2:
                break
            J = np.empty((6, 6))
            for i in range(6):                      # finite-difference Jacobian (6 extra FK calls)
                dq = q.copy(); dq[i] += self.fd
                p2, R2 = self.fk(dq)
                J[:3, i] = (p2 - p) / self.fd
                J[3:, i] = _rot_error(R, R2) / self.fd
            step = J.T @ np.linalg.solve(J @ J.T + self.damping * np.eye(6), e)
            step *= min(1.0, self.max_step / (np.abs(step).max() + 1e-12))
            q = np.clip(q + step, self.lo, self.hi)
        return q


class OpenG1Kinematics:
    """Name lookups and per-leg FK for the Open G1 MuJoCo model (pelvis at the origin, level)."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self._kd = mujoco.MjData(model)            # scratch data, only used for kinematics
        J = lambda n: model.joint(n)
        self.qadr, self.dadr, self.range = {}, {}, {}
        for s in SIDES:
            names = [f"{s}_{j}_joint" for j in LEG_JOINTS]
            self.qadr[s] = np.array([J(n).qposadr[0] for n in names])
            self.dadr[s] = np.array([J(n).dofadr[0] for n in names])
            self.range[s] = np.array([J(n).range for n in names])
        self.foot_body = {s: model.body(f"{s}_ankle_roll_link").id for s in SIDES}
        # sole depth below the ankle roll frame, from the foot contact spheres
        fb = self.foot_body["left"]
        g = [i for i in range(model.ngeom) if model.geom_bodyid[i] == fb and model.geom_type[i] == mujoco.mjtGeom.mjGEOM_SPHERE]
        self.sole_depth = float(max(-(model.geom_pos[i][2] - model.geom_size[i][0]) for i in g)) if g else 0.035
        self.ik = {s: LegIK(self._make_fk(s), self.range[s]) for s in SIDES}

    def _make_fk(self, side):
        kd, adr, body = self._kd, self.qadr[side], self.foot_body[side]

        def fk(q):
            kd.qpos[:] = 0.0
            kd.qpos[3] = 1.0                       # pelvis at origin, identity orientation
            kd.qpos[adr] = q
            mujoco.mj_kinematics(self.model, kd)
            return kd.xpos[body].copy(), kd.xmat[body].reshape(3, 3).copy()
        return fk


# ---------------------------------------------------------------------------- controller
class WalkingController:
    """Call `ctrl = controller(data)` every physics step. Set `controller.v_cmd` (m/s) any time.

    `start_time` is when stepping begins (it stands still before that). The first step is a
    weight shift only; feet start lifting from the second step.
    """

    def __init__(self, model: mujoco.MjModel, params: GaitParams | None = None, start_time: float = 1.0):
        self.m, self.p = model, params or GaitParams()
        self.kin = OpenG1Kinematics(model)
        self.start_time = start_time
        self.v_cmd = 0.0
        self.pelvis = model.body("pelvis").id

        act = lambda n: model.actuator(n).id
        self.act_leg = {s: {j: act(f"{s}_{j}") for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee")} for s in SIDES}
        self.act_ankle = {s: (act(f"{s}_ankle_A"), act(f"{s}_ankle_B")) for s in SIDES}
        self.act_waist = act("waist_yaw")
        self.waist_q, self.waist_d = model.joint("waist_yaw_joint").qposadr[0], model.joint("waist_yaw_joint").dofadr[0]
        # ankle linkage: rows = motors (A, B), cols = joints (pitch, roll); tendon length = J q
        self.ankle_J = {}
        for s in SIDES:
            Jm = np.zeros((2, 2))
            jp, jr = model.joint(f"{s}_ankle_pitch_joint").id, model.joint(f"{s}_ankle_roll_joint").id
            for row, ten in enumerate((f"{s}_ankle_A", f"{s}_ankle_B")):
                t = model.tendon(ten).id
                for w in range(model.tendon_adr[t], model.tendon_adr[t] + model.tendon_num[t]):
                    col = {jp: 0, jr: 1}[model.wrap_objid[w]]
                    Jm[row, col] = model.wrap_prm[w]
            self.ankle_J[s] = Jm
        self.act_lim = model.actuator_ctrlrange.copy()
        # arm servos
        self.arm_act = {n: act(n) for n in [f"{s}_{j}" for s in SIDES for j in
                        ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]}
        self.reset()

    # ------------------------------------------------------------------ setup
    def reset(self):
        p = self.p
        self.x = {s: p.foot_x for s in SIDES}          # ankle x targets (pelvis frame)
        self.y_off = {s: 0.0 for s in SIDES}           # sideways foot-placement offsets
        self.swing0 = {s: None for s in SIDES}         # (x, y_off) at lift-off while swinging
        self.v_filt = np.zeros(2)
        self.vref_filt = np.zeros(2)                   # reference passed through the same filter (no lag error)
        self.next_plan = -1.0
        self.q_des = {s: self.stand_pose(s) for s in SIDES}
        self.weight = {"left": 0.5, "right": 0.5}
        self.arm_des = self.arm_pose(0.0)

    def stand_pose(self, side, q0=None):
        p = self.p
        target = np.array([p.foot_x, SIDE_SIGN[side] * p.foot_y, -p.leg_height])
        seed = np.array([-0.3, 0.0, 0.0, 0.6, -0.3, 0.0])  # knee bent: keeps IK off the straight-leg singularity
        q = self.kin.ik[side].solve(target, np.eye(3), seed if q0 is None else q0)
        return self.kin.ik[side].solve(target, np.eye(3), q)          # second pass to converge fully

    def initial_qpos(self, qpos0):
        """Standing qpos: crouched legs from IK, feet just touching the floor."""
        q = qpos0.copy()
        for s in SIDES:
            q[self.kin.qadr[s]] = self.q_des[s]
        p_ankle, _ = self.kin._make_fk("left")(self.q_des["left"])
        q[0:3] = [0.0, 0.0, -p_ankle[2] + self.kin.sole_depth + 0.001]
        q[3:7] = [1, 0, 0, 0]
        for n, a in self.arm_des.items():
            q[self.m.joint(n + "_joint").qposadr[0]] = a
        return q

    def arm_pose(self, swing):
        # swing > 0: left arm forward (right leg forward). Negative shoulder pitch = arm forward.
        return {"left_shoulder_pitch": 0.1 - swing, "right_shoulder_pitch": 0.1 + swing,
                "left_shoulder_roll": 0.15, "right_shoulder_roll": -0.15,
                "left_elbow": 0.3, "right_elbow": 0.3}

    # ------------------------------------------------------------------ state estimate
    def _tilt(self, data):
        """Pelvis roll, pitch (rad), body-frame rates, yaw-frame horizontal velocity and yaw."""
        R = data.xmat[self.pelvis].reshape(3, 3)
        g = R.T @ np.array([0.0, 0.0, -1.0])            # gravity direction in the pelvis frame
        pitch, roll = np.arcsin(np.clip(g[0], -1, 1)), -np.arcsin(np.clip(g[1], -1, 1))
        w = data.qvel[3:6]                              # free joint: angular velocity in body frame
        yaw = np.arctan2(R[1, 0], R[0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        vx, vy = data.qvel[0], data.qvel[1]
        v_head = np.array([c * vx + s * vy, -s * vx + c * vy])
        return roll, pitch, w, v_head, yaw

    # ------------------------------------------------------------------ gait planner (50 Hz)
    def _plan(self, data):
        p = self.p
        dt = 1.0 / p.plan_hz
        roll, pitch, w, v, yaw = self._tilt(data)
        self.v_filt += p.vel_filter * (v - self.v_filt)
        tau = data.time - self.start_time
        T, ds = p.step_time, p.double_support
        z = {s: -p.leg_height for s in SIDES}
        sway, vy_ref = 0.0, 0.0
        if tau < 0:                                     # standing
            self.weight = {"left": 0.5, "right": 0.5}
            for s in SIDES:
                self.x[s] += 0.1 * (p.foot_x - self.x[s])
        else:
            k, phi = int(tau // T), (tau / T) % 1.0
            amp = p.sway * min(1.0, tau / T)            # ramp the sway in over the first step
            sway = amp * np.sin(np.pi * tau / T)
            vy_ref = amp * np.pi / T * np.cos(np.pi * tau / T)
            self.vref_filt += p.vel_filter * (np.array([self.v_cmd, vy_ref]) - self.vref_filt)
            stance = "left" if k % 2 == 0 else "right"
            swing = "right" if stance == "left" else "left"
            lifting = k >= 1 and ds / 2 <= phi < 1 - ds / 2
            # weight share for the torso term: 1 on the stance leg in single support
            share = 1.0 if lifting else 0.5 + 0.5 * np.clip(abs(sway) / max(amp, 1e-6), 0, 1)
            self.weight = {stance: share, swing: 1.0 - share}

            self.swing0[stance] = None
            self.x[stance] -= self.v_cmd * dt           # stance foot moves back as the body goes forward
            if lifting:
                if self.swing0[swing] is None:          # lift-off
                    self.swing0[swing] = (self.x[swing], self.y_off[swing])
                s = (phi - ds / 2) / (1 - ds)
                b = s * s * (3 - 2 * s)                 # smoothstep
                dv = self.v_filt - self.vref_filt
                dx = np.clip(p.k_x * dv[0], -p.max_dx, p.max_dx)
                dy = np.clip(p.k_y * dv[1], -p.max_dy, p.max_dy)
                # a foot is down for T(1 + ds), sliding back v T(1 + ds): land half of that in front
                x_land = p.foot_x + self.v_cmd * T * (1 + ds) / 2 + dx
                x0, y0 = self.swing0[swing]
                self.x[swing] = x0 + (x_land - x0) * b
                self.y_off[swing] = y0 + (dy - y0) * b
                z[swing] += p.swing_height * np.sin(np.pi * s)
            else:
                self.swing0[swing] = None
                self.x[swing] -= self.v_cmd * dt

        # targets -> IK. Stance feet: level in the pelvis frame (the PD then levels the pelvis).
        # Swing foot: level in the world, so it lands flat even if the pelvis is tilted.
        R_tilt = _rpy(roll, pitch)
        for side in SIDES:
            y = SIDE_SIGN[side] * p.foot_y - sway + self.y_off[side]
            y = SIDE_SIGN[side] * max(SIDE_SIGN[side] * y, 0.05)   # never cross the centre line
            target, R_t = np.array([self.x[side], y, z[side]]), np.eye(3)
            if self.swing0[side] is not None:
                target, R_t = R_tilt.T @ target, R_tilt.T
            self.q_des[side] = self.kin.ik[side].solve(target, R_t, self.q_des[side])

        sep = self.x["right"] - self.x["left"]
        self.arm_des = self.arm_pose(p.arm_swing * sep)
        self._fb = (roll, pitch, w)

    # ------------------------------------------------------------------ PD (every physics step)
    def __call__(self, data):
        if data.time >= self.next_plan:
            self._plan(data)
            self.next_plan = data.time + 1.0 / self.p.plan_hz - 1e-9
        p, ctrl = self.p, np.zeros(self.m.nu)
        roll, pitch, w = self._fb
        for s in SIDES:
            q = data.qpos[self.kin.qadr[s]]
            qd = data.qvel[self.kin.dadr[s]]
            tau = np.array([p.kp[j] * (self.q_des[s][i] - q[i]) - p.kd[j] * qd[i] for i, j in enumerate(LEG_JOINTS)])
            # keep the pelvis level with the stance hip (a hip torque pushes the pelvis the other way)
            tau[0] += self.weight[s] * (p.torso_kp * pitch + p.torso_kd * w[1])
            tau[1] += self.weight[s] * (p.torso_kp * roll + p.torso_kd * w[0])
            for i, j in enumerate(("hip_pitch", "hip_roll", "hip_yaw", "knee")):
                ctrl[self.act_leg[s][j]] = tau[i]
            f = np.linalg.solve(self.ankle_J[s].T, tau[4:6])   # J^T f = tau_ankle
            ctrl[list(self.act_ankle[s])] = f
        ctrl[self.act_waist] = -p.kp["waist_yaw"] * data.qpos[self.waist_q] - p.kd["waist_yaw"] * data.qvel[self.waist_d]
        for n, a in self.arm_act.items():
            ctrl[a] = self.arm_des.get(n, 0.0)
        return np.clip(ctrl, self.act_lim[:, 0], self.act_lim[:, 1])


def _rpy(roll, pitch):
    cr, sr, cp, sp = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Ry @ Rx


def ctrl_to_action(env, ctrl):
    """Map raw actuator values (torques / servo angles) onto the env's [-1, 1] action."""
    u = env.unwrapped
    return (2.0 * (ctrl - u._ctrl_lo) / (u._ctrl_hi - u._ctrl_lo) - 1.0).astype(np.float32)


# ---------------------------------------------------------------------------- running it
def speed_profile(t, start_time, speed, march=2.0, ramp=3.0):
    """Stand until start_time, step in place for `march` s, then ramp to `speed` over `ramp` s."""
    return float(np.clip((t - start_time - march) / ramp, 0.0, 1.0) * speed)


def rollout(env, params=None, speed=0.2, seconds=15.0, start_time=1.0, seed=0, init_noise=0.0, on_step=None):
    """Walk the Open G1 in an `OpenG1-Stand-v0` env made with frame_skip=1 (500 Hz control).

    `on_step(env, controller)` is called after every physics step; return False to stop early.
    Returns a dict: alive_time, distance (m forward), lateral (m), fell.
    """
    u = env.unwrapped
    env.reset(seed=seed)
    ctrl = WalkingController(u.model, params, start_time=start_time)
    qvel = np.zeros(u.model.nv)
    if init_noise:
        qvel[:6] = np.random.default_rng(seed).normal(0.0, init_noise, 6)
    u.set_state(ctrl.initial_qpos(u.data.qpos), qvel)
    x0, y0 = u.data.qpos[0], u.data.qpos[1]
    fell = False
    for _ in range(int(round(seconds / u.dt))):
        ctrl.v_cmd = speed_profile(u.data.time, start_time, speed)
        _, _, terminated, truncated, _ = env.step(ctrl_to_action(env, ctrl(u.data)))
        if terminated:
            fell = True
            break
        if truncated or (on_step is not None and on_step(env, ctrl) is False):
            break
    return {"alive_time": float(u.data.time), "distance": float(u.data.qpos[0] - x0),
            "lateral": float(u.data.qpos[1] - y0), "fell": fell}


def make_env(**kwargs):
    """`OpenG1-Stand-v0` at 500 Hz control (frame_skip=1), no reset noise, no time limit."""
    import gymnasium as gym
    import openG1  # noqa: F401  (registers the environments)
    kwargs.setdefault("max_episode_steps", 10 ** 9)
    return gym.make("OpenG1-Stand-v0", frame_skip=1, reset_noise_scale=0.0, **kwargs)
