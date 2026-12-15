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
    tracer_sensibilite(df_sens, save_path=str(p_sens))
    assert p_sens.exists() and p_sens.stat().st_size > 0
