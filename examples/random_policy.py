"""Run the Gymnasium env with random actions.

python examples/random_policy.py          # Open G1
python examples/random_policy.py micro    # G1 micro
"""
from openG1._display_env import fix_snap_env
fix_snap_env(reexec=True)   # must run before anything opens a window (VS Code snap fix)

import sys

import gymnasium as gym
import openG1  # noqa: F401  (registers the environments)

env_id = "G1Micro-Stand-v0" if (len(sys.argv) > 1 and sys.argv[1] == "micro") else "OpenG1-Stand-v0"
env = gym.make(env_id, render_mode="human")
obs, info = env.reset(seed=0)
for _ in range(2000):
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    if terminated or truncated:
        obs, info = env.reset()
env.close()
