"""
test_algos.py - Tests unitaires pour les algorithmes (algos.py).
"""

import pytest
import numpy as np
from optim_core import sphere, rastrigin, DEFAULT_BOUNDS, generer_instance_tsp
from algos import (
    algo_genetique,
    algo_genetique_tsp,
    pso,
    aco_tsp,
    aco_continu,
    clonalg,
    ALGOS_CONTINUS
)


@pytest.mark.parametrize("nom_algo, algo_func", ALGOS_CONTINUS.items())
@pytest.mark.parametrize("budget", [35, 120, 300])
def test_budget_exact_algos_continus(nom_algo, algo_func, budget):
    """Vérifie que chaque algorithme s'arrête exactement au budget spécifié."""
    sol, fit, hist = algo_func(
        sphere,
        dim=3,
        bornes=DEFAULT_BOUNDS["sphere"],
        budget=budget,
        seed=42
    )
    assert len(hist) == budget, f"{nom_algo} n'a pas respecté le budget exact ({len(hist)} != {budget})"
    assert fit == hist[-1], f"{nom_algo} fitness final différent de l'historique"


@pytest.mark.parametrize("nom_algo, algo_func", ALGOS_CONTINUS.items())
def test_bornes_respectees(nom_algo, algo_func):
    """Vérifie que les solutions trouvées restent strictement dans l'intervalle des bornes."""
    lower, upper = DEFAULT_BOUNDS["rastrigin"]
    sol, fit, _ = algo_func(
        rastrigin,
        dim=5,
        bornes=(lower, upper),
        budget=500,
        seed=42
    )
    assert np.all(sol >= lower - 1e-9), f"{nom_algo} solution inférieure à lower"
    assert np.all(sol <= upper + 1e-9), f"{nom_algo} solution supérieure à upper"


@pytest.mark.parametrize("nom_algo, algo_func", ALGOS_CONTINUS.items())
def test_reproductibilite_graine(nom_algo, algo_func):
    """Vérifie qu'une même graine produit un résultat strictement identique."""
    sol1, fit1, hist1 = algo_func(sphere, dim=4, bornes=DEFAULT_BOUNDS["sphere"], budget=400, seed=99)
    sol2, fit2, hist2 = algo_func(sphere, dim=4, bornes=DEFAULT_BOUNDS["sphere"], budget=400, seed=99)

    assert np.isclose(fit1, fit2), f"{nom_algo} fitness non reproductible"
    assert np.allclose(sol1, sol2), f"{nom_algo} position non reproductible"
    assert hist1 == hist2, f"{nom_algo} historique non reproductible"


def test_algo_genetique_tsp_invariant_permutation():
    """Vérifie l'invariant de permutation et le respect du budget pour le GA TSP."""
    _, D = generer_instance_tsp(n_villes=20, seed=42)
    budget = 500
    tour, cout, hist = algo_genetique_tsp(D, budget=budget, seed=123)

    # Invariants
    assert len(tour) == 20, "Taille du tour incorrecte"
    assert len(set(tour)) == 20, "Villes dupliquées dans le tour (invariant violé)"
    assert set(tour) == set(range(20)), "Toutes les villes doivent être visitées"
    assert cout > 0.0, "Coût nul ou négatif"
    assert len(hist) == budget, f"Budget non respecté : {len(hist)} != {budget}"

    # Reproductibilité
    tour2, cout2, _ = algo_genetique_tsp(D, budget=budget, seed=123)
    assert np.array_equal(tour, tour2)
    assert np.isclose(cout, cout2)


def test_aco_tsp_invariant_permutation():
    """Vérifie l'invariant de permutation et le respect du budget pour ACO TSP."""
    _, D = generer_instance_tsp(n_villes=20, seed=42)
    budget = 400
    tour, cout, hist = aco_tsp(D, budget=budget, seed=123)

    assert len(tour) == 20
    assert len(set(tour)) == 20
    assert set(tour) == set(range(20))
    assert cout > 0.0
    assert len(hist) == budget

    tour2, cout2, _ = aco_tsp(D, budget=budget, seed=123)
    assert np.array_equal(tour, tour2)
    assert np.isclose(cout, cout2)


def test_pso_cours_w_convergence_divergence():
    """
    Vérification de l'hypothèse du cours :
    - w = 0.7 converge vers l'optimum.
    - w = 1.2 diverge ou présente un fitness nettement plus dégradé.
    """
    # Critère du cours : w=0.7 appartient au régime convergent (fitness < 1.0),
    # tandis que w=1.2 provoque une divergence des vitesses/positions.
    dim = 5
    budget = 2500
    seed = 42

    _, fit_convergent, _ = pso(sphere, dim=dim, bornes=DEFAULT_BOUNDS["sphere"], budget=budget, seed=seed, w=0.7)
    _, fit_divergent, _ = pso(sphere, dim=dim, bornes=DEFAULT_BOUNDS["sphere"], budget=budget, seed=seed, w=1.2)

    # w = 0.7 doit donner une valeur beaucoup plus proche de 0 que w = 1.2
    assert fit_convergent < fit_divergent, (
        f"L'inertie w=0.7 ({fit_convergent}) devrait mieux converger que w=1.2 ({fit_divergent})"
    )
    assert fit_convergent < 1.0, f"w=0.7 n'a pas convergé : {fit_convergent}"


@pytest.mark.parametrize("nom_algo, algo_func", ALGOS_CONTINUS.items())
def test_algos_ameliorent_valeur_initiale(nom_algo, algo_func):
    """Vérifie que chaque algorithme améliore strictement sa valeur initiale sur Sphere."""
    _, fit, hist = algo_func(
        sphere,
        dim=3,
        bornes=DEFAULT_BOUNDS["sphere"],
        budget=500,
        seed=42,
    )
    assert hist[-1] == fit
    assert hist[-1] < hist[0], f"{nom_algo} n'a pas amélioré sa valeur initiale ({hist[0]} -> {hist[-1]})"


def test_tsp_50_villes_invariants():
    """Vérifie les invariants de permutation et le budget pour TSP 50 villes (GA et ACO)."""
    _, D50 = generer_instance_tsp(n_villes=50, seed=42)
    budget = 600
    for nom, algo_tsp in (("GA_TSP", algo_genetique_tsp), ("ACO_TSP", aco_tsp)):
        tour, cout, hist = algo_tsp(D50, budget=budget, seed=7)
        assert len(tour) == 50, f"{nom} taille tour incorrecte"
        assert len(set(tour)) == 50, f"{nom} permutation invalide"
        assert set(tour) == set(range(50))
        assert cout > 0.0
        assert len(hist) == budget


def test_comparer_dataframe_et_resume():
    """Vérifie le contrat de comparer() et resumer_comparaison() sur continu + TSP."""
    import json
    from algos import comparer, resumer_comparaison, executer_optimisation, executer_tsp

    _, D20 = generer_instance_tsp(n_villes=20, seed=42)
    df_cont = comparer(
        optimiseurs=["PSO", "GA"],
        problemes={"sphere_3d": ("sphere", 3), "rastrigin_3d": ("rastrigin", 3)},
        budget=120,
        graines=[0, 1],
    )
    assert list(df_cont.columns) == [
        "algo",
        "probleme",
        "graine",
        "meilleure_valeur",
        "historique_convergence",
    ]
    assert len(df_cont) == 2 * 2 * 2
    assert all(len(h) == 120 for h in df_cont["historique_convergence"])

    resume = resumer_comparaison(df_cont)
    assert set(resume.keys()) == {"sphere_3d", "rastrigin_3d"}
    assert set(resume["sphere_3d"].keys()) == {"PSO", "GA"}
    assert set(resume["sphere_3d"]["PSO"].keys()) == {"moyenne", "mediane", "pire", "ecart_type"}
    json.dumps(resume)  # Aucun type NumPy non sérialisable

    df_tsp = comparer(
        optimiseurs=["GA_TSP", "ACO_TSP"],
        problemes={"tsp_20": D20},
        budget=100,
        graines=2,
    )
    assert len(df_tsp) == 4
    assert all(len(h) == 100 for h in df_tsp["historique_convergence"])

    res_opt = executer_optimisation("PSO", "sphere", dim=3, budget=100, seed=42)
    res_tsp = executer_tsp(nb_villes=20, budget=100, seed=42, algo="GA_TSP")
    json.dumps(res_opt)
    json.dumps(res_tsp)


def test_import_package_src_et_gardes_petite_pop():
    """Vérifie l'import via package src.agent_tp_sma et le cas pop_size < tournament_size."""
    from src.agent_tp_sma import ALGOS_CONTINUS as ALGOS_PKG, comparer, algo_genetique

    assert set(ALGOS_PKG.keys()) == {"GA", "PSO", "ACO", "CLONALG"}
    assert callable(comparer)
    sol, fit, hist = algo_genetique(sphere, dim=2, bornes=(-5.0, 5.0), budget=30, seed=1, pop_size=2, tournament_size=5)
    assert len(sol) == 2
    assert len(hist) == 30
    assert np.isfinite(fit)
