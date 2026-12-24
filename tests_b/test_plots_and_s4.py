"""
test_plots_and_s4.py - Tests unitaires Membre B pour les helpers S4 et graphiques S5.
"""

import json
import matplotlib
matplotlib.use("Agg")

import pytest
from agent_tp_sma import (
    ALGOS_CONTINUS,
    ALGOS_TSP,
    comparer,
    etude_sensibilite,
    executer_comparaison_tsp,
    generer_instance_tsp,
    plus_proche_voisin,
    calculer_mann_whitney,
)
from plots import (
    tracer_boxplots,
    tracer_courbes_convergence,
    tracer_grille_convergences,
    tracer_sensibilite,
    tracer_tsp_comparaison,
)


def test_mann_whitney_helper_et_json():
    """Vérifie le test Mann-Whitney sur cas distincts et cas dégénéré identique."""
    res_diff = calculer_mann_whitney([0.01, 0.02, 0.015, 0.012, 0.018], [5.0, 6.0, 5.5, 5.2, 5.8])
    assert res_diff["significatif"] is True
    assert 0.0 <= res_diff["p_value"] < 0.05
    json.dumps(res_diff)

    res_same = calculer_mann_whitney([1.0, 1.0, 1.0], [1.0, 1.0, 1.0])
    assert res_same["significatif"] is False
    assert res_same["p_value"] == 1.0
    json.dumps(res_same)


def test_executer_comparaison_tsp_et_sensibilite():
    """Vérifie executer_comparaison_tsp (S4) et etude_sensibilite (S5)."""
    res_tsp = executer_comparaison_tsp(nb_villes=20, budget=120, nb_graines=2, seed_instance=42)
    assert set(res_tsp["resultats"].keys()) == {"GA_TSP", "ACO_TSP"}
    assert res_tsp["reference_plus_proche_voisin"] > 0.0
    json.dumps(res_tsp)

    df_sens = etude_sensibilite(
        "PSO",
        ("sphere", 3),
        [("w=0.7", {"w": 0.7}), ("w=1.2", {"w": 1.2})],
        budget=100,
        graines=2,
    )
    assert list(df_sens.columns) == [
        "configuration",
        "algo",
        "graine",
        "meilleure_valeur",
        "historique_convergence",
    ]
    assert len(df_sens) == 4


def test_plots_generation_sans_erreur(tmp_path):
    """Vérifie que toutes les fonctions de src/plots.py génèrent des PNG valides."""
    df_cont = comparer(
        {"GA": ALGOS_CONTINUS["GA"], "PSO": ALGOS_CONTINUS["PSO"]},
        {"sphere_d2": ("sphere", 2), "rastrigin_d2": ("rastrigin", 2)},
        budget=80,
        graines=2,
    )

    p_conv = tmp_path / "conv.png"
    tracer_courbes_convergence(df_cont, "sphere_d2", save_path=str(p_conv))
    assert p_conv.exists() and p_conv.stat().st_size > 0

    p_grille = tmp_path / "grille.png"
    tracer_grille_convergences(df_cont, save_path=str(p_grille))
    assert p_grille.exists() and p_grille.stat().st_size > 0

    p_box = tmp_path / "box.png"
    tracer_boxplots(df_cont, save_path=str(p_box))
    assert p_box.exists() and p_box.stat().st_size > 0

    _, D20 = generer_instance_tsp(20, seed=42)
    _, ppv20 = plus_proche_voisin(D20)
    df_tsp = comparer(ALGOS_TSP, {"TSP 20": D20}, budget=80, graines=2)
    p_tsp = tmp_path / "tsp.png"
    tracer_tsp_comparaison(df_tsp, {"TSP 20": ppv20}, save_path=str(p_tsp))
    assert p_tsp.exists() and p_tsp.stat().st_size > 0

    df_sens = etude_sensibilite(
        "PSO",
        ("sphere", 2),
        [("w=0.7", {"w": 0.7}), ("w=1.2", {"w": 1.2})],
        budget=80,
        graines=2,
    )
    p_sens = tmp_path / "sens.png"
    tracer_sensibilite(df_sens, reference_line=(1.0, "Réf"), save_path=str(p_sens))
    assert p_sens.exists() and p_sens.stat().st_size > 0


def test_compatibilite_adapters_et_cas_limites(tmp_path):
    """Vérifie les adaptateurs fitness_functions/optimizers et la validation des cas limites."""
    import pandas as pd
    from fitness_functions import (
        BOUNDS,
        FUNCTIONS,
        generate_tsp_instance,
        nearest_neighbor_tsp,
        tsp_fitness,
    )
    from optimizers import ALGORITHMS
    from optim_core import CompteurEvaluations, rosenbrock

    assert set(FUNCTIONS.keys()) == {"sphere", "rastrigin", "rosenbrock"}
    assert set(ALGORITHMS.keys()) == {"PSO", "ACO", "CLONALG", "GA"}
    _, D = generate_tsp_instance(n_cities=10, seed=7)
    tour, dist = nearest_neighbor_tsp(D)
    assert len(tour) == 10 and dist == pytest.approx(tsp_fitness(tour, D))

    pos, fit, hist = ALGORITHMS["GA"](FUNCTIONS["sphere"], dim=2, bounds=BOUNDS["sphere"], budget=120, seed=0)
    assert len(pos) == 2 and len(hist) == 120 and fit >= 0.0

    with pytest.raises(ValueError):
        CompteurEvaluations(FUNCTIONS["sphere"], budget=0)
    with pytest.raises(ValueError):
        rosenbrock([1.0])

    # Cas limites de comparer, etude_sensibilite et calculer_mann_whitney
    df_str = comparer(["PSO"], ["sphere"], budget=40, graines=1)
    assert len(df_str) == 1
    with pytest.raises(ValueError):
        comparer([], ["sphere"], budget=40, graines=1)
    with pytest.raises(ValueError):
        comparer(["PSO"], ["inconnue"], budget=40, graines=1)
    with pytest.raises(ValueError):
        comparer(["PSO"], ["sphere"], budget=0, graines=1)
    with pytest.raises(ValueError):
        comparer(["PSO"], ["sphere"], budget=40, graines=[])
    with pytest.raises(ValueError):
        calculer_mann_whitney([], [1.0])
    with pytest.raises(ValueError):
        etude_sensibilite("INCONNU", ("sphere", 2), [("cfg", {})], budget=40, graines=1)

    df_vide = pd.DataFrame(columns=["algo", "probleme", "graine", "meilleure_valeur", "historique_convergence"])
    with pytest.raises(ValueError):
        tracer_courbes_convergence(df_vide, "sphere_d2")
    with pytest.raises(ValueError):
        tracer_boxplots(df_vide)
    with pytest.raises(ValueError):
        tracer_grille_convergences(df_vide)
    with pytest.raises(ValueError):
        tracer_tsp_comparaison(df_vide, {})
    with pytest.raises(ValueError):
        tracer_sensibilite(pd.DataFrame(columns=["configuration", "algo", "graine", "meilleure_valeur", "historique_convergence"]))
