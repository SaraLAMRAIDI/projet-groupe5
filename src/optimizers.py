"""
optimizers.py - Adaptateur de compatibilité vers `algos.py`.
Projet 5 : Optimisation multi-agents (PSO, ACO, CLONALG, GA)
Rôle : Membre B (Quant / Python)

Conserve la signature historique en anglais `(fitness_func, dim, bounds, budget, seed=42, **params)`
et le dictionnaire `ALGORITHMS`, tout en déléguant les calculs au noyau unique `algos.py`
(garantissant le contrôle strict du budget via `CompteurEvaluations`).
"""

from typing import Any, Callable, Dict, List, Tuple
import numpy as np

try:
    from .algos import (
        aco_continu as _aco_continu,
        algo_genetique as _algo_genetique,
        clonalg as _clonalg,
        pso as _pso,
    )
except ImportError:
    from algos import (
        aco_continu as _aco_continu,
        algo_genetique as _algo_genetique,
        clonalg as _clonalg,
        pso as _pso,
    )


def pso(
    fitness_func: Callable[[np.ndarray], float],
    dim: int,
    bounds: Tuple[float, float],
    budget: int,
    seed: int = 42,
    pop_size: int = 50,
    w: float = 0.7,
    c1: float = 1.4,
    c2: float = 1.4,
    **kwargs: Any,
) -> Tuple[np.ndarray, float, List[float]]:
    """Délègue l'optimisation PSO à `algos.pso`."""
    return _pso(
        fitness_func,
        dim=dim,
        bornes=bounds,
        budget=budget,
        seed=seed,
        pop_size=pop_size,
        w=w,
        c1=c1,
        c2=c2,
        **kwargs,
    )


def ga(
    fitness_func: Callable[[np.ndarray], float],
    dim: int,
    bounds: Tuple[float, float],
    budget: int,
    seed: int = 42,
    pop_size: int = 50,
    pc: float = 0.8,
    pm: float = 0.1,
    tournament_size: int = 3,
    **kwargs: Any,
) -> Tuple[np.ndarray, float, List[float]]:
    """Délègue l'algorithme génétique continu à `algos.algo_genetique`."""
    return _algo_genetique(
        fitness_func,
        dim=dim,
        bornes=bounds,
        budget=budget,
        seed=seed,
        pop_size=pop_size,
        pc=pc,
        pm=pm,
        tournament_size=tournament_size,
        **kwargs,
    )


def clonalg(
    fitness_func: Callable[[np.ndarray], float],
    dim: int,
    bounds: Tuple[float, float],
    budget: int,
    seed: int = 42,
    pop_size: int = 50,
    clone_factor: float = 0.2,
    beta: float = 1.0,
    replace_rate: float = 0.1,
    **kwargs: Any,
) -> Tuple[np.ndarray, float, List[float]]:
    """Délègue l'algorithme clonal CLONALG à `algos.clonalg`."""
    return _clonalg(
        fitness_func,
        dim=dim,
        bornes=bounds,
        budget=budget,
        seed=seed,
        pop_size=pop_size,
        clone_factor=clone_factor,
        beta=beta,
        replace_rate=replace_rate,
        **kwargs,
    )


def aco(
    fitness_func: Callable[[np.ndarray], float],
    dim: int,
    bounds: Tuple[float, float],
    budget: int,
    seed: int = 42,
    pop_size: int = 50,
    q: float = 0.5,
    xi: float = 0.85,
    **kwargs: Any,
) -> Tuple[np.ndarray, float, List[float]]:
    """Délègue la colonie de fourmis continue ACO_R à `algos.aco_continu`."""
    return _aco_continu(
        fitness_func,
        dim=dim,
        bornes=bounds,
        budget=budget,
        seed=seed,
        pop_size=pop_size,
        q=q,
        xi=xi,
        **kwargs,
    )


# Dictionnaire de routage conservé pour compatibilité ascendante
ALGORITHMS: Dict[str, Callable] = {
    "PSO": pso,
    "ACO": aco,
    "CLONALG": clonalg,
    "GA": ga,
}

__all__ = ["pso", "ga", "aco", "clonalg", "ALGORITHMS"]
