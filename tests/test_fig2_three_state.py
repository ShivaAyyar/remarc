"""Tests for pop_size plumbing and the examples/fig2_three_state.py evaluator."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from remarc.core.landscapes import Landscape
from remarc.envs.utils import define_three_state_landscapes
from remarc.envs.wright_fisher_env import ThreeGenotypeEnv, WrightFisherEnv

SCRIPT = Path(__file__).resolve().parent.parent / "examples" / "fig2_three_state.py"


@pytest.fixture(scope="module")
def fig2():
    spec = importlib.util.spec_from_file_location("fig2_three_state", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    "cls, seq_length, ls",
    [
        (WrightFisherEnv, 2, np.array([1.0, 1.1, 0.9, 1.05])),
        (ThreeGenotypeEnv, 2, np.array([0.994, 0.997, 1.009])),
    ],
)
def test_get_env_pop_size(cls, seq_length, ls):
    kw = dict(landscape_list=[Landscape(seq_length, sigma=0.0, ls=ls)], seq_length=seq_length)
    train, test = cls.get_env(1, 1, pop_size=5000, **kw)
    assert train.get_env_attr("pop_size") == [5000]
    assert test.get_env_attr("pop_size") == [5000]
    train, test = cls.get_env(1, 1, **kw)  # default unchanged
    assert train.get_env_attr("pop_size") == [10000]
    assert test.get_env_attr("pop_size") == [10000]


def test_simplex_grid(fig2):
    g = fig2.simplex_grid(4)
    assert len(g) == 15  # (res+1)(res+2)/2
    assert np.allclose(g.sum(axis=1), 1.0)
    assert g.min() >= 0


@pytest.mark.parametrize("dt", [1, 10])
def test_evaluate_matches_single_env(fig2, dt):
    """Lockstep evaluator reproduces a hand-stepped env, with upstream's fitness convention."""
    ls = define_three_state_landscapes()
    # Deterministic given x but switches drug often, so a drug/fitness misalignment shows.
    choose = lambda x: (np.rint(x * 5000) @ [0, 7919, 104729]).astype(int) % 4
    counts, actions, fitness = fig2.evaluate(choose, dt, ls, n_reps=1, seed=7)
    assert len(np.unique(actions)) > 1

    np.random.seed(7)
    env = fig2.make_env(dt, ls)
    env.reset()
    assert env.pop_size == 5000 and env.mutation_rate == 1e-3
    x = env.freqs.copy()
    a = int(choose(x[None])[0])
    expected_fit = [x @ ls[a]]
    expected_x = [x]
    for _ in range(fig2.GENERATIONS // dt):
        env.step(a)
        expected_fit.append(env.avg_fitness())  # new population under drug just applied
        expected_x.append(env.freqs.copy())
        a = int(choose(env.freqs[None])[0])

    assert counts.shape == (1, fig2.GENERATIONS // dt + 1, 3)
    assert np.all(counts.sum(axis=2) == 5000)
    assert np.allclose(counts[0] / 5000, expected_x)
    assert np.allclose(fitness[0], expected_fit, atol=1e-6)
    assert counts[0, 0, 0] == 5000  # starts at wild type
