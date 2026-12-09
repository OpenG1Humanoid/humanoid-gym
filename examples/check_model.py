"""Load an Open G1 model, print a summary, and open the passive viewer.

python examples/check_model.py          # full robot
python examples/check_model.py upper    # upper body only
python examples/check_model.py micro    # G1 micro
"""
from openG1._display_env import fix_snap_env
fix_snap_env(reexec=True)   # must run before anything opens a window (VS Code snap fix)

import sys

import mujoco
import mujoco.viewer
from openG1 import MICRO_XML, MODEL_XML, UPPER_XML, check_meshes

xml = {"upper": UPPER_XML, "micro": MICRO_XML}.get(sys.argv[1] if len(sys.argv) > 1 else "", MODEL_XML)
check_meshes(xml)
model = mujoco.MjModel.from_xml_path(xml)
data = mujoco.MjData(model)
print(f"{xml}\nbodies {model.nbody}  joints {model.njnt}  actuators {model.nu}  total mass {sum(model.body_mass):.2f} kg")
for i in range(model.nu):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
    print(f"  {name:28s} ctrlrange {model.actuator_ctrlrange[i]}  forcerange {model.actuator_forcerange[i]}")
mujoco.viewer.launch(model, data)
