"""Build the G1 micro simulation model from the G1_micro hardware repo.

The G1 micro (github.com/OpenG1Humanoid/G1_micro) is the Unitree G1 shrunk to 0.35 (about 45 cm) and
edited for 23x12 micro servos. This script writes
  * src/openG1/assets/mesh/g1m_*.STL   - one sim mesh per body (the printed pieces of that body merged:
                                         body + lids), in metres, in the MuJoCo body frame, reduced
                                         by vertex clustering
  * tools/micro_mass.json              - kinematics, masses, centres of mass, inertias, servo layout and
                                         the ankle linkage, so the XML can be rewritten without the repo
  * src/openG1/assets/g1_micro.xml     - the MuJoCo model

usage:
  python tools/micro/build_sim_micro.py /path/to/G1_micro --g1 /path/to/unitree_ros/robots/g1_description
  python tools/micro/build_sim_micro.py --xml        # rewrite g1_micro.xml from tools/micro_mass.json only
                                                     # (after editing SERVO, RANGE or HORN_ZERO below)

What comes from where:
  * kinematics   G1_micro/generator/g1.py: the G1 rev 1.0 URDF scaled by 0.35, with the micro's stretches
                 (pelvis 5 mm wider each side, shoulder block 27 mm longer, upper arm 13 mm longer).
                 It reads the Unitree URDF, so pass --g1 (or set G1_DESCRIPTION).
  * meshes       G1_micro/STL/assembly/*.stl (every piece in robot coordinates at the zero pose, mm).
  * servos       G1_micro/generator/placements.json (where each servo sits) and, for the two ankle crank
                 servos in each calf, G1_micro/generator/g1build.py's ankle layout. If g1build can't be
                 imported (it needs the compiled voxelize helper), the ankle values already in
                 tools/micro_mass.json are reused.
  * masses       printed pieces with the same rule as G1_micro's parts.md (PLA 1.24 g/cm3, 0.8 mm skin,
                 15 % infill), plus the servos as boxes at their pockets, plus the torso electronics.

Body frames all sit at their joint's axis point, lined up with the world at the zero pose, and the
joint axes are given in that frame. Joint names, zero pose and signs are the G1's, so G1 poses map
one-to-one (the elbow's 0 is the G1's 0, a 90 deg bend).
"""
import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

GYM = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(GYM / "tools" / "legs"))
from build_sim_legs import combine, load_stl, mass_props, reduce, save_stl  # noqa: E402

OUT_MESH = GYM / "src" / "openG1" / "assets" / "mesh"
OUT_JSON = GYM / "tools" / "micro_mass.json"
OUT_XML = GYM / "src" / "openG1" / "assets" / "g1_micro.xml"

S = 0.35                     # G1 -> micro scale
FACE_TARGET = 30000          # sim mesh face budget per body

# ---------------------------------------------------------------- servos (edit to match yours)
# tau: stall torque at 6 V (N.m); travel: total rotation (deg); g: mass (g);
# arm / damp / fric: armature (kg.m2), damping (N.m.s/rad), friction loss (N.m) - estimates for geared
# micro servos, the same values the Open G1 model uses for its MG92B wrists.
SERVO = {
    "MG92B": dict(tau=0.343, travel=180.0, g=13.8, arm=0.0006, damp=0.02, fric=0.005),   # 3.5 kg.cm
    "MG90S": dict(tau=0.216, travel=180.0, g=13.4, arm=0.0006, damp=0.02, fric=0.005),   # 2.2 kg.cm
}
KP_ERR = 0.1                 # rad: servo reaches full torque at ~6 deg of error (kp = tau / KP_ERR)
# which servo drives which joint (G1_micro README, "Servos")
JOINT_SERVO = {"hip_pitch": "MG92B", "hip_roll": "MG92B", "hip_yaw": "MG92B", "knee": "MG92B",
               "ankle": "MG92B", "waist_yaw": "MG92B", "shoulder_pitch": "MG92B",
               "shoulder_roll": "MG90S", "shoulder_yaw": "MG90S", "elbow": "MG90S"}

# Joint ranges the micro's parts allow (deg, left side; right = mirror), from G1_micro/generator/g1build.py.
# Elbow: the printed forearms touch the stretched upper arm below -45 deg (G1_micro REPRINT.md).
RANGE = {"hip_pitch": (-130, 90), "hip_roll": (-25, 90), "hip_yaw": (-90, 90), "knee": (-5, 140),
         "waist_yaw": (-90, 90), "shoulder_pitch": (-175, 120), "shoulder_roll": (-20, 120),
         "shoulder_yaw": (-120, 120), "elbow": (-45, 120), "ankle_pitch": (-45, 30), "ankle_roll": (-15, 15)}
# Joint angle (deg, left side) at the middle of each servo's travel. G1_micro fits every horn with the
# joint at 0, so the servo reaches HORN_ZERO +- travel/2. If you fit a horn at another angle (say the
# knee at 45 so it reaches 140), put that angle here and rerun with --xml.
HORN_ZERO = {k: 0.0 for k in RANGE}

# torso electronics (g), placed where G1_micro/report/torso_bay.json puts them. Estimates; weigh yours.
ELEC_G = {"pca": 9.0, "pca_plugs": 22.0, "battery": 20.0, "ubec": 8.0, "promini": 3.0, "imu": 3.0}

# printed mass rule, as G1_micro/generator/g1export.py
PLA = 1.24e-3                # g/mm3
SKIN = 0.8                   # mm (2 perimeters' worth of solid skin)
INFILL = 0.15

# servo case in the servo frame (G1_micro/generator/design.py): origin at the spline top, +z out of the
# spline, +x along the case. Used as a solid box for the servo's mass and inertia.
CASE_LO = np.array([-6.15, -6.25, -31.6])
CASE_HI = np.array([17.35, 6.25, -6.3])

MIR = np.array([1.0, -1.0, 1.0])
f6 = lambda v: " ".join("%.6g" % x for x in v)


def body_name(link):
    return {"torso": "torso_link", "head": "head_link", "left_elbow": "left_elbow_link",
            "right_elbow": "right_elbow_link"}.get(link, link)


def jbase(j):
    return j.replace("left_", "").replace("right_", "")


# ---------------------------------------------------------------- mass helpers (mm, g)
def printed(tri):
    """printed mass (g), com, inertia: the solid's shape scaled to the printed mass"""
    a = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum() / 2
    m1, c, I1 = mass_props(tri, rho=1.0)          # m1 = volume (mm3)
    vol = abs(m1)
    shell = min(vol, a * SKIN)
    m = PLA * (shell + INFILL * max(vol - shell, 0.0))
    return m, c, I1 * (m / m1)


def box(m, centre, size, R=np.eye(3)):
    a, b, c = size
    I = m / 12.0 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])
    return m, np.asarray(centre, float), R @ I @ R.T


def servo_box(o, x, z, g):
    R = np.stack([x, np.cross(z, x), z], 1)
    return box(g, o + R @ ((CASE_LO + CASE_HI) / 2), CASE_HI - CASE_LO, R)


# ---------------------------------------------------------------- ankle linkage
def _rot(k, a):
    k = np.asarray(k, float) / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def crank_angle(sv, PP, PR, p, r):
    """Exact crank angle (rad, about the servo's spline axis) that puts the rod's ends at its length,
    for ankle pitch p and roll r. sv: dict(o, z, tip, stud) in mm, world, zero pose."""
    from scipy.optimize import brentq
    o, z, tip, st0 = (np.asarray(sv[k], float) for k in ("o", "z", "tip", "stud"))
    L = np.linalg.norm(tip - st0)
    st = PP + _rot((0, 1, 0), p) @ ((PR - PP) + _rot((1, 0, 0), r) @ (st0 - PR))
    piv = o + (tip - o) @ z * z
    return brentq(lambda c: np.linalg.norm(piv + _rot(z, c) @ (tip - piv) - st) - L, -1.5, 1.5)


def ankle_side(sv, PP, PR):
    """J (crank = J [pitch, roll] near zero), the crank range the ankle range needs, and how far the linear
    map is off over that range (deg)."""
    h = 1e-4
    J = np.array([[(crank_angle(v, PP, PR, h, 0) - crank_angle(v, PP, PR, -h, 0)) / (2 * h),
                   (crank_angle(v, PP, PR, 0, h) - crank_angle(v, PP, PR, 0, -h)) / (2 * h)] for v in sv])
    lo_p, hi_p = np.radians(RANGE["ankle_pitch"]); lo_r, hi_r = np.radians(RANGE["ankle_roll"])
    grid = [(p, r) for p in np.linspace(lo_p, hi_p, 11) for r in np.linspace(lo_r, hi_r, 7)]
    C = np.array([[crank_angle(v, PP, PR, p, r) for v in sv] for p, r in grid])
    lin = np.array(grid) @ J.T
    return J, C.min(0), C.max(0), float(np.degrees(np.abs(C - lin).max()))


# ---------------------------------------------------------------- build from the hardware repo
def build(repo, g1dir):
    repo = Path(repo).resolve()
    gen = repo / "generator"
    if g1dir:
        os.environ["G1_DESCRIPTION"] = str(Path(g1dir).resolve())
    sys.path.insert(0, str(gen))
    import g1                                                   # noqa: E402  (G1_micro/generator)
    old = json.loads(OUT_JSON.read_text()) if OUT_JSON.is_file() else {}

    J = g1.micro_joints()                  # name -> (parent link, child link, point (G1 mm), axis, G1 lim)
    links = list(g1.micro_links()) + ["head"]
    parent = {c: (p, j) for j, (p, c, *_ ) in J.items()}
    parent["head"] = ("torso", None)
    # body origins (micro mm, world, zero pose)
    origin = {"pelvis": np.array([0.0, 0.0, g1.PELVIS_Z * S])}
    for j, (p, c, pt, a, lim) in J.items():
        origin[c] = pt * S
    origin["head"] = origin["torso"]

    # ---- servos: host link + frame (mm, world)
    PL = {k: v for k, v in json.loads((gen / "placements.json").read_text()).items() if not k.startswith("_")}
    servos = []
    for k, p in PL.items():
        o, x, z = (np.array(p[t], float) for t in ("o", "x", "z"))
        servos.append(dict(joint=k, host=p["host"], o=o, x=x, z=z))
        if k.startswith("left_"):
            servos.append(dict(joint=k.replace("left_", "right_"), host=p["host"].replace("left_", "right_"),
                               o=o * MIR, x=x * MIR, z=z * MIR))
    try:
        cwd = os.getcwd(); os.chdir(gen)
        import g1build as gb                                    # noqa: E402
        os.chdir(cwd)
        ank = []
        for a, tag in zip(gb.ANK, ("A", "B")):                  # A = upper servo (long rod), B = lower
            ank.append(dict(tag=tag, o=a["S"].o.tolist(), x=a["S"].R[:, 0].tolist(), z=a["S"].R[:, 2].tolist(),
                            tip=gb.crank_tip(a).tolist(), stud=gb.heel_stud(a).tolist()))
        ank.sort(key=lambda d: -d["o"][2])
        ankle_src = "g1build"
    except Exception as e:                                      # noqa: BLE001
        os.chdir(cwd)
        if "ankle" not in old:
            raise SystemExit(f"can't import G1_micro/generator/g1build.py ({e}) and no cached ankle layout in "
                             f"{OUT_JSON}. Compile the helpers (g++ -O2 -o voxelize voxelize.cpp, same for dist) "
                             "in G1_micro/generator and rerun.")
        ank = old["ankle"]["servos"]; ankle_src = "cached"
    for d in ank:
        for side, M in (("left", np.ones(3)), ("right", MIR)):
            servos.append(dict(joint=f"{side}_ankle_{d['tag']}", host=f"{side}_knee_link",
                               o=np.array(d["o"]) * M, x=np.array(d["x"]) * M, z=np.array(d["z"]) * M))

    # ---- ankle linkage, per side (mm, world, zero pose)
    ankle = {"servos": ank, "source": ankle_src}
    for side, M in (("left", np.ones(3)), ("right", MIR)):
        PP = J[f"{side}_ankle_pitch"][2] * S; PR = J[f"{side}_ankle_roll"][2] * S
        sv = [dict(tag=d["tag"], o=(np.array(d["o"]) * M).tolist(), z=(np.array(d["z"]) * M).tolist(),
                   tip=(np.array(d["tip"]) * M).tolist(), stud=(np.array(d["stud"]) * M).tolist()) for d in ank]
        ankle[side] = dict(PP=PP.tolist(), PR=PR.tolist(), cranks=sv)
    for side in ("left", "right"):
        a = ankle[side]
        Jac, lo, hi, err = ankle_side(a["cranks"], np.array(a["PP"]), np.array(a["PR"]))
        rods = [round(float(np.linalg.norm(np.subtract(c["tip"], c["stud"]))), 1) for c in a["cranks"]]
        a.update(jacobian_at_zero=Jac.tolist(), linear_error_deg=round(err, 2), rod_mm=rods)
        print(f"{side} ankle: crank ~ J [pitch, roll] near 0, J = {np.round(Jac, 3).tolist()}, rods {rods} mm "
              f"(the model uses the exact linkage; the linear map would be off by up to {err:.1f} deg)")

    # ---- meshes + masses
    asm = repo / "STL" / "assembly"
    pieces = {}
    for f in sorted(asm.glob("*.stl")):
        stem = f.stem
        if stem == "torso_body":                                # superseded by torso_back + torso_cover
            continue
        link = "head" if stem.startswith("head") else stem.rsplit("_", 1)[0]
        pieces.setdefault(link, []).append(f)
    missing = [l for l in links if l not in pieces]
    if missing:
        raise SystemExit(f"no assembly STLs for {missing} in {asm}")
    OUT_MESH.mkdir(parents=True, exist_ok=True)
    bodies = {}
    for link in links:
        o = origin[link]
        tri = np.concatenate([load_stl(p) for p in pieces[link]]) - o          # body frame, mm
        items = [printed(load_stl(p) - o) for p in pieces[link]]
        plastic_g = sum(i[0] for i in items)
        sv_here = [s for s in servos if s["host"] == link]
        for s in sv_here:
            g = SERVO[JOINT_SERVO["ankle" if "ankle" in s["joint"] else jbase(s["joint"])]]["g"]
            items.append(servo_box(s["o"] - o, s["x"], s["z"], g))
        elec = {}
        if link == "torso":
            bay = json.loads((repo / "report" / "torso_bay.json").read_text())["layout"]
            for k, g in ELEC_G.items():
                items.append(box(g, np.array(bay[k]["centre"]) - o, bay[k]["size_xyz"]))
                elec[k] = bay[k]["centre"]
        m, c, I = combine(items)
        red = reduce(tri, FACE_TARGET)
        name = body_name(link)
        save_stl(OUT_MESH / f"g1m_{name}.STL", red / 1000.0, f"g1m_{name}")
        bodies[name] = dict(link=link, origin_mm=o.tolist(), mass=m / 1000.0, com=(c / 1000.0).tolist(),
                            I=(I * 1e-9).tolist(), plastic_g=round(plastic_g, 1),
                            servos=[s["joint"] for s in sv_here], pieces=[p.name for p in pieces[link]],
                            faces=len(red))
        if elec:
            bodies[name]["electronics_mm"] = elec
        print(f"  {name:28s} {m:6.1f} g  (plastic {plastic_g:5.1f} g, {len(sv_here)} servo)  {len(red)} faces")

    # ---- joints
    joints = {}
    for j, (p, c, pt, a, lim) in J.items():
        joints[j] = dict(parent=body_name(p), child=body_name(c), axis=(a / np.linalg.norm(a)).tolist(),
                         g1_range_deg=np.degrees(lim).tolist())
    # foot contact spheres (G1's, scaled) and hand sites, in body frames (m)
    urdf = ET.parse(g1.URDF).getroot()
    hand = {}
    for side in ("left", "right"):
        lk = urdf.find(f"link[@name='{side}_wrist_roll_rubber_hand']/inertial/origin")
        com = np.array([float(v) for v in lk.get("xyz").split()]) * 1000
        Tw = g1.WT[f"{side}_wrist_roll_rubber_hand"]
        hand[side] = ((Tw[:3, :3] @ com + Tw[:3, 3]) * S - origin[f"{side}_elbow"]) / 1000.0
    imu = (np.array(bodies["torso_link"]["electronics_mm"]["imu"]) - origin["torso"]) / 1000.0
    data = dict(
        note="written by tools/micro/build_sim_micro.py from github.com/OpenG1Humanoid/G1_micro",
        scale=S, pelvis_z=float(origin["pelvis"][2] / 1000.0),
        bodies=bodies, joints=joints, parent={body_name(k): body_name(v[0]) for k, v in parent.items()},
        body_pos={body_name(k): ((origin[k] - origin[parent[k][0]]) / 1000.0).tolist() for k in parent},
        hand_site={k: v.tolist() for k, v in hand.items()}, imu_site=imu.tolist(),
        foot_spheres=dict(radius=0.005 * S, pos=[[x * S, y * S, -0.03 * S] for x, y in
                                                ((-0.05, 0.025), (-0.05, -0.025), (0.12, 0.03), (0.12, -0.03))]),
        ankle=ankle,
        total_mass_g=round(sum(b["mass"] for b in bodies.values()) * 1000, 1))
    OUT_JSON.write_text(json.dumps(data, indent=1))
    print(f"total {data['total_mass_g']:.0f} g -> {OUT_JSON.relative_to(GYM)}")
    return data


# ---------------------------------------------------------------- MJCF
def joint_limits(j):
    """(joint range, servo used) in rad: micro part range, G1 range and the servo's reach, intersected"""
    b = jbase(j); right = j.startswith("right_")
    lo, hi = RANGE[b]
    hz = HORN_ZERO[b]
    if right and b in ("hip_roll", "shoulder_roll"):
        lo, hi, hz = -hi, -lo, -hz
    return lo, hi, hz


# passive ankle joints (the cross on two pins, rod ball links): estimates
ANKLE_JOINT = dict(arm=1e-5, damp=0.005, fric=0.002)
CRANK_G = 1.0                 # single-arm horn used as the crank (g)
ROD_SOLREF = "0.004 1"        # stiffness of the fixed-length rods (time constant, damping ratio)


def write_xml(data, contact_excludes=()):
    Jd = data["joints"]
    kids = {}
    for b, p in data["parent"].items():
        kids.setdefault(p, []).append(b)
    jnt_of = {v["child"]: k for k, v in Jd.items()}
    lim = {}
    for j, d in Jd.items():
        b = jbase(j)
        lo, hi, hz = joint_limits(j)
        g_lo, g_hi = d["g1_range_deg"]
        if b.startswith("ankle"):              # passive: the parts' range; the crank servos limit the rest
            lim[j] = np.radians([max(lo, g_lo), min(hi, g_hi)])
            continue
        half = SERVO[JOINT_SERVO[b]]["travel"] / 2
        lim[j] = np.radians([max(lo, g_lo, hz - half), min(hi, g_hi, hz + half)])
    # ankle cranks: geometry in body frames, crank range from the exact linkage over the ankle range
    sp_a = SERVO[JOINT_SERVO["ankle"]]
    half_a = np.radians(sp_a["travel"] / 2)
    crank = {}
    for side in ("left", "right"):
        a = data["ankle"][side]
        PP, PR = np.array(a["PP"]), np.array(a["PR"])
        knee_o = np.array(data["bodies"][f"{side}_knee_link"]["origin_mm"])
        foot_o = np.array(data["bodies"][f"{side}_ankle_roll_link"]["origin_mm"])
        _, c_lo, c_hi, _ = ankle_side(a["cranks"], PP, PR)
        for i, c in enumerate(a["cranks"]):
            o, z, tip, stud = (np.array(c[k]) for k in ("o", "z", "tip", "stud"))
            piv = o + (tip - o) @ z * z
            crank[(side, c["tag"])] = dict(pos=(piv - knee_o) / 1000, axis=z, tip=(tip - piv) / 1000,
                                           stud=(stud - foot_o) / 1000,
                                           ctrl=(max(c_lo[i], -half_a), min(c_hi[i], half_a)))

    rgba = {"pelvis": "0.30 0.31 0.34 1", "torso_link": "0.92 0.92 0.90 1", "head_link": "0.30 0.31 0.34 1",
            "ankle_pitch_link": "0.30 0.31 0.34 1", "ankle_roll_link": "0.30 0.31 0.34 1"}
    col = lambda b: next((v for k, v in rgba.items() if b.endswith(k)), "0.92 0.92 0.90 1")
    out = []

    def body(b, ind):
        d = data["bodies"][b]
        I = np.array(d["I"])
        pos = data["body_pos"][b] if b != "pelvis" else [0, 0, data["pelvis_z"]]
        out.append(f'{ind}<body name="{b}" pos="{f6(pos)}">')
        i2 = ind + "  "
        servos = ", ".join(d["servos"]) or "no servos"
        out.append(f'{i2}<inertial pos="{f6(d["com"])}" mass="{d["mass"]:.5f}" '
                   f'fullinertia="{f6([I[0,0], I[1,1], I[2,2], I[0,1], I[0,2], I[1,2]])}"/>'
                   f'   <!-- printed {d["plastic_g"]} g + servos: {servos} -->')
        if b == "pelvis":
            out.append(f'{i2}<freejoint name="floating_base_joint"/>')
        elif b in jnt_of:
            j = jnt_of[b]
            lo, hi = lim[j]
            if jbase(j).startswith("ankle"):
                p = ANKLE_JOINT
            else:
                sp = SERVO[JOINT_SERVO[jbase(j)]]; p = dict(arm=sp["arm"], damp=sp["damp"], fric=sp["fric"])
            out.append(f'{i2}<joint name="{j}_joint" axis="{f6(Jd[j]["axis"])}" range="{lo:.4f} {hi:.4f}" '
                       f'armature="{p["arm"]:.5g}" damping="{p["damp"]:.5g}" frictionloss="{p["fric"]:.5g}"/>')
        out.append(f'{i2}<geom class="visual" mesh="g1m_{b}" rgba="{col(b)}"/>')
        if b.endswith("ankle_roll_link"):
            fs = data["foot_spheres"]
            for p in fs["pos"]:
                out.append(f'{i2}<geom class="foot" size="{fs["radius"]:.5g}" pos="{f6(p)}"/>')
            side = b.split("_")[0]
            for t in "AB":
                out.append(f'{i2}<site name="{side}_ankle_{t}_stud" class="rod" pos="{f6(crank[(side, t)]["stud"])}"/>'
                           f'   <!-- heel stud, rod {t} -->')
        elif not b.endswith("ankle_pitch_link"):
            out.append(f'{i2}<geom class="collision" mesh="g1m_{b}"/>')
        if b.endswith("knee_link"):
            side = b.split("_")[0]
            for t in "AB":
                c = crank[(side, t)]
                lo, hi = -half_a, half_a
                tip = c["tip"]
                out.append(f'{i2}<body name="{side}_ankle_{t}_crank" pos="{f6(c["pos"])}">'
                           f'   <!-- {JOINT_SERVO["ankle"]} {"upper" if t == "A" else "lower"} crank servo, horn behind the calf -->')
                out.append(f'{i2}  <inertial pos="{f6(tip / 2)}" mass="{CRANK_G / 1000:.4g}" diaginertia="2e-8 2e-8 2e-8"/>')
                out.append(f'{i2}  <joint name="{side}_ankle_{t}_joint" axis="{f6(c["axis"])}" range="{lo:.4f} {hi:.4f}" '
                           f'armature="{sp_a["arm"]:.5g}" damping="{sp_a["damp"]:.5g}" frictionloss="{sp_a["fric"]:.5g}"/>')
                out.append(f'{i2}  <geom class="crank" fromto="0 0 0 {f6(tip)}"/>')
                out.append(f'{i2}  <site name="{side}_ankle_{t}_tip" class="rod" pos="{f6(tip)}"/>')
                out.append(f"{i2}</body>")
        if b == "torso_link":
            out.append(f'{i2}<site name="imu_in_torso" size="0.004" pos="{f6(data["imu_site"])}"/>'
                       '   <!-- MPU-6050 on the inside of the front cover -->')
        if b.endswith("elbow_link"):
            side = b.split("_")[0]
            out.append(f'{i2}<site name="{side}_hand" size="0.005" pos="{f6(data["hand_site"][side])}"/>')
        for c in kids.get(b, []):
            body(c, i2)
        out.append(f"{ind}</body>")

    hdr = f"""<mujoco model="g1_micro">
  <!-- G1 micro: the Unitree G1 shrunk to 0.35 (about 45 cm) and edited for 23x12 micro servos
       (github.com/OpenG1Humanoid/G1_micro). Written by tools/micro/build_sim_micro.py; don't edit by hand.
       * every body is the printed pieces of that part (body + lids) from G1_micro/STL/assembly
       * kinematics: G1 rev 1.0 scaled by 0.35, pelvis 5 mm wider each side, shoulder block 27 mm longer,
         upper arm 13 mm longer. Joint names, zero pose and signs are the G1's (elbow 0 = 90 deg bend).
       * 21 servos, all position actuators: MG92B on the legs, ankle cranks, waist and shoulder pitch,
         MG90S on shoulder roll, shoulder yaw and elbow. No wrist joints: hand fused to the forearm.
       * ankles: the real linkage. Two crank servos in each calf (A upper with the long rod, B lower with
         the short rod) turn single-arm horns; rods (spatial tendons held at their length) push the heel
         studs. The ankle pitch and roll joints are passive; the ankle actuators command crank angles.
       * masses: printed pieces (PLA, 0.8 mm skin, 15 % infill) + servos + torso electronics,
         total {data['total_mass_g']:.0f} g -->
  <compiler angle="radian" meshdir="mesh" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <default>
    <default class="visual"><geom type="mesh" contype="0" conaffinity="0" group="1" density="0"/></default>
    <default class="collision"><geom type="mesh" group="3" rgba="0.7 0.7 0.7 1"/></default>
    <default class="foot"><geom type="sphere" rgba="0.2 0.2 0.2 1"/></default>
    <default class="crank"><geom type="capsule" size="0.0015" contype="0" conaffinity="0" group="1" density="0" rgba="0.9 0.6 0.2 1"/></default>
    <default class="rod"><site size="0.001" rgba="0.9 0.6 0.2 1"/></default>
  </default>
  <asset>"""
    out.append(hdr)
    for b in data["bodies"]:
        out.append(f'    <mesh name="g1m_{b}" file="g1m_{b}.STL"/>')
    out.append("""    <texture type="skybox" builtin="flat" rgb1="0 0 0" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="10 10" reflectance="0.2"/>
  </asset>
  <worldbody>
    <light pos="1 0 3.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>""")
    body("pelvis", "    ")
    out.append("  </worldbody>")
    out.append("  <tendon>")
    for side in ("left", "right"):
        for t in "AB":
            out.append(f'    <spatial name="{side}_ankle_{t}_rod" width="0.0008" rgba="0.75 0.75 0.78 1">'
                       f'<site site="{side}_ankle_{t}_tip"/><site site="{side}_ankle_{t}_stud"/></spatial>')
    out.append("  </tendon>")
    out.append("  <equality>")
    out.append("    <!-- each rod keeps its length (its length at the zero pose) -->")
    for side in ("left", "right"):
        for t in "AB":
            out.append(f'    <tendon tendon1="{side}_ankle_{t}_rod" solref="{ROD_SOLREF}"/>')
    out.append("  </equality>")
    if contact_excludes:
        out.append("  <contact>")
        out.append("    <!-- the printed parts collide as convex hulls: skip the pairs whose hulls overlap at the zero\n"
                   "         pose, or when a joint between them moves (found by the builder) -->")
        for a, b in contact_excludes:
            out.append(f'    <exclude body1="{a}" body2="{b}"/>')
        out.append("  </contact>")
    out.append("  <actuator>")
    out.append(f"    <!-- hobby servos as position actuators; kp = stall torque / {KP_ERR} rad (full torque at ~6 deg error) -->")
    order = [j for side in ("left", "right") for j in Jd if j.startswith(side) and not jbase(j).startswith(("shoulder", "elbow"))]
    order += ["waist_yaw"] + [j for side in ("left", "right") for j in Jd if j.startswith(side) and jbase(j).startswith(("shoulder", "elbow"))]
    for j in order:
        b = jbase(j)
        if b == "ankle_pitch":
            side = j.split("_")[0]
            for t in "AB":
                lo, hi = crank[(side, t)]["ctrl"]
                out.append(f'    <position name="{side}_ankle_{t}" joint="{side}_ankle_{t}_joint" kp="{sp_a["tau"] / KP_ERR:.3f}" '
                           f'ctrlrange="{lo:.4f} {hi:.4f}" forcerange="{-sp_a["tau"]} {sp_a["tau"]}"/>'
                           f'   <!-- {JOINT_SERVO["ankle"]} crank; range = what the ankle range needs -->')
            continue
        if b == "ankle_roll":
            continue
        sp = SERVO[JOINT_SERVO[b]]; lo, hi = lim[j]
        out.append(f'    <position name="{j}" joint="{j}_joint" kp="{sp["tau"] / KP_ERR:.3f}" ctrlrange="{lo:.4f} {hi:.4f}" '
                   f'forcerange="{-sp["tau"]} {sp["tau"]}"/>   <!-- {JOINT_SERVO[b]} -->')
    out.append("  </actuator>")
    out.append("""  <sensor>
    <gyro name="imu-torso-angular-velocity" site="imu_in_torso" noise="5e-4" cutoff="34.9"/>
    <accelerometer name="imu-torso-linear-acceleration" site="imu_in_torso" noise="1e-2" cutoff="157"/>
  </sensor>
</mujoco>""")
    OUT_XML.write_text("\n".join(out) + "\n")
    return OUT_XML


def find_excludes(data):
    """Body pairs to skip: hull overlaps at q = 0 (any pair), and hull overlaps of bodies at most two
    joints apart while one joint between them sweeps its range (the real parts were checked clear
    through those ranges by G1_micro's generator, so those hull contacts aren't real)."""
    import mujoco
    xml = write_xml(data)
    m = mujoco.MjModel.from_xml_path(str(xml)); d = mujoco.MjData(m)
    par = {i: m.body_parentid[i] for i in range(1, m.nbody)}

    def chain(i):
        c = [i]
        while c[-1] != 0:
            c.append(par[c[-1]])
        return c

    def dist(a, b):
        ca, cb = chain(a), chain(b)
        common = next(x for x in ca if x in cb)
        return ca.index(common) + cb.index(common)

    def pairs():
        mujoco.mj_forward(m, d)
        out = set()
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if b1 and b2:
                out.add(tuple(sorted((b1, b2))))
        return out

    q0 = m.qpos0.copy(); q0[2] += 1.0           # lift off the floor
    d.qpos[:] = q0
    excl = pairs()
    for j in range(1, m.njnt):
        lo, hi = m.jnt_range[j]
        for a in np.linspace(lo, hi, 25):
            d.qpos[:] = q0; d.qpos[m.jnt_qposadr[j]] = a
            excl |= {p for p in pairs() if dist(*p) <= 2}
    name = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i)
    return sorted((name(a), name(b)) for a, b in excl)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo", nargs="?", help="path to the G1_micro repo")
    ap.add_argument("--g1", help="unitree_ros/robots/g1_description (or set G1_DESCRIPTION)")
    ap.add_argument("--xml", action="store_true", help="only rewrite g1_micro.xml from tools/micro_mass.json")
    a = ap.parse_args()
    if a.xml:
        data = json.loads(OUT_JSON.read_text())
    elif a.repo:
        data = build(a.repo, a.g1)
    else:
        ap.error("give the G1_micro repo path, or --xml")
    ex = find_excludes(data)
    print(f"{len(ex)} contact excludes")
    print("wrote", write_xml(data, ex).relative_to(GYM))
