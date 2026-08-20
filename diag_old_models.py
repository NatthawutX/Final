"""Were the March 2026 models behind MARL_vs_Baseline_Comparison.png collapsed?

Those checkpoints were trained on the pre-refactor env and cannot be loaded into
the current one (different observation size), so instead of running SUMO we probe
the policy directly: feed it a wide spread of observation vectors and see whether
its action ever changes. A policy that emits the same action for every input it is
ever shown is a constant controller, whatever its reward curve looked like.

Three probe distributions, so the answer cannot hinge on one being off-manifold:
  uniform[0,1]  - the range normalized queue/phase features actually live in
  space.sample()- the model's own declared observation space
  sweeps        - one feature swept 0->1 at a time, others held mid-range
"""
import os
import sys

import numpy as np

sys.argv = [sys.argv[0]]  # SB3 imports can trip over stray argv

from stable_baselines3 import PPO, DQN, A2C
from sb3_contrib import QRDQN

# Extract the historical checkpoints first, e.g.:
#   mkdir -p old_models
#   for a in PPO DQN A2C QRDQN; do
#     git show 7d9ae78:models_sb3/$a/best_model.zip > old_models/${a}_best.zip
#   done
D = os.environ.get("OLD_MODELS_DIR", "old_models")

rng = np.random.default_rng(0)

for algo, cls in [("PPO", PPO), ("DQN", DQN), ("A2C", A2C), ("QRDQN", QRDQN)]:
    path = f"{D}/{algo}_best.zip"
    model = cls.load(path, device="cpu")
    space = model.observation_space
    dim = int(np.prod(space.shape))

    probes = {}
    probes["uniform[0,1]"] = rng.random((2000, dim)).astype(np.float32)
    probes["space.sample()"] = np.stack([space.sample() for _ in range(2000)]).astype(np.float32)

    sweeps = []
    for f in range(dim):
        base = np.full((25, dim), 0.5, dtype=np.float32)
        base[:, f] = np.linspace(0.0, 1.0, 25)
        sweeps.append(base)
    probes["feature sweeps"] = np.concatenate(sweeps, axis=0)

    print(f"\n=== {algo}  (obs dim {dim}, from git 7d9ae78) ===")
    for name, batch in probes.items():
        acts = np.array([int(model.predict(o, deterministic=True)[0]) for o in batch])
        share1 = float((acts == 1).mean())
        verdict = "CONSTANT" if min(share1, 1 - share1) < 0.001 else "varies"
        print(f"  {name:<15} switch={share1*100:6.2f}%   {verdict}")
