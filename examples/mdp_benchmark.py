"""Time and memory of the SHEPHERD MDP on random (RMF) landscapes, one Slurm array task per run.

    python examples/mdp_benchmark.py --task $SLURM_ARRAY_TASK_ID

Peak RAM uses the stdlib `resource` module, so this runs on Linux only.
"""

import argparse
import resource
import sys
import time
from pathlib import Path

import pandas as pd

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))
sys.path.append(str(project_root / "examples"))

from new_runtime_comparison_randgen import load_dataset, make_eval_env, solve_mdp
from remarc.agents.shepherd_eval import ShepherdMDP

SEEDS = [0, 1, 2]
# (N loci, L, drugs); runs shared between sweeps are listed once.
CONFIGS = (
    [(3, 4, D) for D in (2, 3, 4, 5)]          # 8 genotypes, L=4, drugs 2-5
    + [(3, 3, D) for D in (100, 200, 300, 400)]  # 8 genotypes, L=3, many drugs
    + [(3, L, 4) for L in (2, 3)]              # 8 genotypes, drugs=4, L=2-4 (L=4 above)
    + [(2, 4, 5)]                              # 4 genotypes, L=4, drugs=5 (8 genotypes above)
)
TASKS = [(N, L, D, seed) for (N, L, D) in CONFIGS for seed in SEEDS]


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux reports kB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, required=True, help=f"0-{len(TASKS) - 1}")
    args = ap.parse_args()
    N, L, D, seed = TASKS[args.task]
    print(f"Task {args.task}: N={N} L={L} drugs={D} seed={seed}")

    # Wrap build_W_and_R to time the build separately and keep P for its size.
    captured = {}
    build = ShepherdMDP.build_W_and_R

    def timed_build(self):
        t0 = time.perf_counter()
        P, R = build(self)
        captured["build_s"] = time.perf_counter() - t0
        captured["P"] = P
        return P, R

    ShepherdMDP.build_W_and_R = timed_build

    landscapes, num_drugs, v_N, g_min, g_max, reward_scale = load_dataset(
        "rmf", N=N, num_drugs=D, seed=seed)
    env = make_eval_env("rmf", landscapes, num_drugs, v_N, 1, reward_scale)  # eval_steps doesn't affect the MDP

    baseline_mb = peak_rss_mb()
    mdp, total_s = solve_mdp(env, L)
    P = captured["P"]

    row = {
        "task": args.task, "N": N, "genotypes": 2**N, "L": L, "drugs": D, "seed": seed,
        "states": mdp.N_states,
        "build_s": captured["build_s"],
        "solve_s": total_s - captured["build_s"],
        "total_s": total_s,
        "baseline_rss_mb": baseline_mb,
        "peak_rss_mb": peak_rss_mb(),
        "P_mb": sum(W.data.nbytes + W.indices.nbytes + W.indptr.nbytes for W in P) / 2**20,
        "P_nnz": sum(W.nnz for W in P),
    }
    print(row)
    out_dir = project_root / "log" / "mdp_benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(out_dir / f"task_{args.task:03d}.csv", index=False)


if __name__ == "__main__":
    main()
