"""Figure 2-style comparison on the SHEPHERD paper's three-genotype landscape.

Trains the RL agent, solves the SHEPHERD MDP, and runs SHEPHERD, RL, Random and
Greedy for 1000 generations from wild type with the paper's settings
(N=5000, mu=1e-3, L=100; SI IV and upstream 3-genotypes.ipynb). Saves the
policies and every replicate's trajectory; plotting is done separately.

    python examples/fig2_three_state.py --dt 1     # or --dt 10

Outputs in log/fig2_three_state/dt{dt}/:
    shepherd_L{L}.npz   solved SHEPHERD policy (ShepherdMDP.save format)
    policies.npz        drug chosen by SHEPHERD, RL and Greedy on a simplex grid
    eval_{agent}.npz    counts (reps, T+1, 3) uint16, actions (reps, T+1) int8,
                        fitness (reps, T+1) float32 at decisions t = 0..T
The RL checkpoint is saved by train_wf_landscapes to log/RL/best_policy_{sig}.pth.

Fitness follows upstream run_wf: fitness[0] = x_0 . f[a_0] and
fitness[t] = x_t . f[a_{t-1}], i.e. the new population under the drug just applied.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from tianshou.data import Batch
from tianshou.env import DummyVectorEnv

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from remarc.agents.greedy_agent import GreedyAgent
from remarc.agents.shepherd_eval import ShepherdMDP
from remarc.agents.tianshou_agent import get_ppo_policy, load_best_fn, train_wf_landscapes
from remarc.core.hyperparameters import Presets as P
from remarc.core.landscapes import Landscape
from remarc.envs.utils import define_three_state_landscapes
from remarc.envs.wright_fisher_env import ThreeGenotypeEnv

# Paper settings (SI IV)
POP_SIZE = 5000
MUTATION_RATE = 1e-3
GENERATIONS = 1000
REWARD_SCALE = 100
AGENTS = ["SHEPHERD", "RL", "Random", "Greedy"]


def make_env(dt, landscapes):
    g_min, g_max = landscapes.min(), landscapes.max()
    return ThreeGenotypeEnv(
        landscape_list=[Landscape(2, sigma=0.0, ls=ls, g_min=g_min, g_max=g_max) for ls in landscapes],
        num_drugs=len(landscapes),
        pop_size=POP_SIZE,
        mutation_rate=MUTATION_RATE,
        gen_per_step=dt,
        total_generations=GENERATIONS,
        random_start=False,  # start from wild type
        stochastic=True,
        reward_scale=REWARD_SCALE,
        delta_multiplier=0.5,
        delta_horizon=5,
        n_frames=1,
    )


def rl_presets(dt, epochs):
    """RL settings from run_plots.py's three_state run, EXCEPT these departures from it:

    pop_size 10000 -> 5000, mutation_rate 1e-5 -> 1e-3   (paper SI IV)
    gen_per_step 10 -> dt (1 or 10)
    episode_steps 500 -> 1000 // dt   (1000 generations per episode)
    Unchanged: lr, epochs, ent_coef, gamma, delta 0.5, delta_horizon 5, batch, network.
    """
    p = P(
        state_shape=(3,),
        num_actions=4,
        buffer_size=20000,
        lr=1e-4,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.1,
        batch_size=64,
        epochs=epochs,
        train_steps_per_epoch=10000,
        reward_scale=REWARD_SCALE,
        gen_per_step=dt,
        dataset="three_state",
        landscape_amplification=1.0,
        test_episodes=5,
        episode_steps=GENERATIONS // dt,  # 1000 generations per training episode
        delta_multiplier=0.5,
        stochastic=True,
        random_start=True,
        n_frames=1,
        delta_horizon=5,
    )
    object.__setattr__(p, "mutation_rate", MUTATION_RATE)
    object.__setattr__(p, "pop_size", POP_SIZE)
    object.__setattr__(p, "n_train_envs", 16)
    object.__setattr__(p, "n_test_envs", 4)
    object.__setattr__(p, "hidden_sizes", [256, 256, 256])
    object.__setattr__(p, "head_sizes", [128])
    return p


def simplex_grid(res):
    """All x = (i, j, k) / res with i + j + k = res."""
    pts = [(i, j, res - i - j) for i in range(res + 1) for j in range(res + 1 - i)]
    return np.array(pts, dtype=np.float64) / res


def evaluate(choose, dt, landscapes, n_reps, seed):
    """Run n_reps replicates in lockstep; choose maps states (R, 3) -> drugs (R,)."""
    np.random.seed(seed)
    n_dec = GENERATIONS // dt
    envs = [make_env(dt, landscapes) for _ in range(n_reps)]
    for e in envs:
        e.reset()

    counts = np.zeros((n_reps, n_dec + 1, 3), dtype=np.uint16)
    actions = np.zeros((n_reps, n_dec + 1), dtype=np.int8)
    for t in range(n_dec + 1):
        x = np.array([e.freqs for e in envs])
        counts[:, t] = np.rint(x * POP_SIZE)
        actions[:, t] = choose(x)
        if t < n_dec:
            for e, a in zip(envs, actions[:, t]):
                e.step(int(a))

    x = counts / POP_SIZE
    applied = np.concatenate([actions[:, :1], actions[:, :-1]], axis=1)  # a_0, a_0, a_1, ...
    fitness = np.einsum("rtg,rtg->rt", x, landscapes[applied]).astype(np.float32)
    return counts, actions, fitness


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dt", type=int, required=True, choices=[1, 10], help="generations per drug decision")
    ap.add_argument("--reps", type=int, default=10000)
    ap.add_argument("--epochs", type=int, default=300, help="RL training epochs")
    ap.add_argument("--L", type=int, default=100, help="SHEPHERD grid points per axis")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="default: log/fig2_three_state/dt{dt}")
    ap.add_argument("--skip-train", action="store_true", help="load the existing RL checkpoint")
    args = ap.parse_args()

    dt = args.dt
    out_dir = args.out or project_root / "log" / "fig2_three_state" / f"dt{dt}"
    out_dir.mkdir(parents=True, exist_ok=True)
    landscapes = define_three_state_landscapes()
    sig = f"fig2_three_state_N{POP_SIZE}_mu{MUTATION_RATE}_dt{dt}_ep{args.epochs}"
    torch.manual_seed(args.seed)

    # --- RL ---
    p = rl_presets(dt, args.epochs)
    if not args.skip_train:
        print(f"Training RL ({sig})...")
        train_wf_landscapes(p, signature=sig, seed=args.seed)
    policy = get_ppo_policy(p, DummyVectorEnv([lambda: make_env(dt, landscapes)])).eval()
    policy = load_best_fn(policy, f"best_policy_{sig}.pth")

    def rl_choose(x):
        with torch.no_grad():
            return np.asarray(policy(Batch(obs=x.astype(np.float32), info={})).act)

    # --- SHEPHERD ---
    mdp = ShepherdMDP.from_env(make_env(dt, landscapes), L=args.L, discount=0.99)
    sh_path = out_dir / f"shepherd_L{args.L}.npz"
    if sh_path.exists():
        print(f"Loading SHEPHERD policy from {sh_path}")
        mdp.load(sh_path)
    else:
        print(f"Solving SHEPHERD MDP (L={args.L}, dt={dt})...")
        mdp.solve()
        mdp.save(sh_path)

    def sh_choose(x):
        return np.array([mdp.get_action(xi) for xi in x])

    # --- Greedy and Random ---
    greedy = GreedyAgent(landscapes)

    def gr_choose(x):
        return np.array([greedy.get_action(xi) for xi in x])

    def rn_choose(x):
        return np.random.randint(len(landscapes), size=len(x))

    # --- Policies on a simplex grid, for the policy diagrams ---
    grid = simplex_grid(200)
    np.savez(
        out_dir / "policies.npz",
        x=grid,
        SHEPHERD=sh_choose(grid),
        RL=rl_choose(grid),
        Greedy=gr_choose(grid),
        landscapes=landscapes,
    )

    # --- Wright-Fisher replicates ---
    choosers = {"SHEPHERD": sh_choose, "RL": rl_choose, "Random": rn_choose, "Greedy": gr_choose}
    for i, name in enumerate(AGENTS):
        print(f"Evaluating {name}: {args.reps} replicates x {GENERATIONS} generations (dt={dt})...")
        counts, actions, fitness = evaluate(choosers[name], dt, landscapes, args.reps, args.seed + i)
        np.savez_compressed(
            out_dir / f"eval_{name}.npz",
            counts=counts, actions=actions, fitness=fitness,
            generations=np.arange(counts.shape[1]) * dt,
            pop_size=POP_SIZE, mutation_rate=MUTATION_RATE, dt=dt, L=args.L, rl_signature=sig,
        )
        g = (fitness - landscapes.min()) / (landscapes.max() - landscapes.min())
        print(f"  normalized mean fitness: start {g[:, 0].mean():.3f}, end {g[:, -1].mean():.3f}")

    print(f"Done. Outputs in {out_dir}")


if __name__ == "__main__":
    main()
