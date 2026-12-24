"""
plots.py - Visualisations expérimentales du Projet 5 (Semaine 5).
Rôle : Membre B (Quant / Python)

Fournit des fonctions réutilisables pour tracer :
1. Les courbes de convergence médianes avec bande interquartile [25%, 75%].
2. Les boxplots comparatifs multi-graines par fonction et dimension.
3. Les comparaisons TSP (20 et 50 villes) face au Plus Proche Voisin.
4. Les études de sensibilité (PSO w/c1/c2, ACO rho/alpha/beta, GA pop_size).
"""

import os
from typing import Optional, Sequence, Tuple, Dict, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PALETTE_ALGOS: Dict[str, str] = {
    "GA": "#1f77b4",
    "PSO": "#2ca02c",
    "ACO": "#ff7f0e",
    "CLONALG": "#d62728",
    "GA_TSP": "#1f77b4",
    "ACO_TSP": "#ff7f0e",
}

COULEURS_DEFAUT = [
    "#1f77b4",
    "#2ca02c",
    "#ff7f0e",
    "#d62728",
    "#9467bd",
    "#8c564b",
]


def _sauvegarder_ou_retourner(fig: plt.Figure, save_path: Optional[str]) -> plt.Figure:
    """Sauvegarde la figure si `save_path` est fourni puis la ferme proprement."""
    if save_path:
        dossier = os.path.dirname(os.path.abspath(save_path))
        if dossier:
            os.makedirs(dossier, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    return fig


def _matrice_historiques(series: Sequence[Sequence[float]]) -> np.ndarray:
    """Aligne une liste d'historiques de convergence en matrice 2D (n_graines, n_evals)."""
    # Tronque à la longueur minimale par sécurité si une série s'est arrêtée avant le budget.
    longueur_min = min(len(h) for h in series)
    return np.array([h[:longueur_min] for h in series], dtype=float)


def _styliser_boxplot(ax: plt.Axes, donnees: Sequence[np.ndarray], labels: Sequence[str]) -> None:
    """Applique un style cohérent (palette algorithmes + médiane noire) sur un axe boxplot."""
    bp = ax.boxplot(donnees, tick_labels=labels, patch_artist=True, showfliers=True)
    for j, patch in enumerate(bp["boxes"]):
        couleur = PALETTE_ALGOS.get(str(labels[j]), COULEURS_DEFAUT[j % len(COULEURS_DEFAUT)])
        patch.set_facecolor(couleur)
        patch.set_alpha(0.55)
    for med in bp["medians"]:
        med.set_color("black")
        med.set_linewidth(1.8)


def tracer_courbes_convergence(
    df: pd.DataFrame,
    probleme: str,
    ax: Optional[plt.Axes] = None,
    titre: Optional[str] = None,
    save_path: Optional[str] = None,
    log_scale: bool = True,
    reference_line: Optional[Tuple[float, str]] = None,
) -> plt.Figure:
    """
    Trace la courbe de convergence médiane avec bande interquartile [25%, 75%]
    pour chaque algorithme présent dans `df` sur un problème donné.
    """
    sous_df = df[df["probleme"] == probleme]
    if sous_df.empty:
        raise ValueError(f"Aucune donnée pour le problème '{probleme}'.")

    fig_creee = ax is None
    if fig_creee:
        fig, ax = plt.subplots(figsize=(8, 5))
    else:
        fig = ax.figure

    for idx, (nom_algo, groupe) in enumerate(sous_df.groupby("algo", sort=False)):
        mat = _matrice_historiques(groupe["historique_convergence"].tolist())
        mediane = np.median(mat, axis=0)
        q25 = np.percentile(mat, 25, axis=0)
        q75 = np.percentile(mat, 75, axis=0)

        if log_scale:
            # Plancher à 1e-12 pour éviter log10(0) lorsque l'optimum exact est atteint.
            mediane = np.maximum(mediane, 1e-12)
            q25 = np.maximum(q25, 1e-12)
            q75 = np.maximum(q75, 1e-12)

        evals_x = np.arange(1, len(mediane) + 1)
        couleur = PALETTE_ALGOS.get(str(nom_algo), COULEURS_DEFAUT[idx % len(COULEURS_DEFAUT)])
        ax.plot(evals_x, mediane, label=f"{nom_algo} (méd: {mediane[-1]:.2e})", color=couleur, lw=2)
        ax.fill_between(evals_x, q25, q75, color=couleur, alpha=0.15)

    if reference_line is not None:
        val_ref, label_ref = reference_line
        ax.axhline(val_ref, color="#555555", linestyle="--", lw=1.5, label=f"{label_ref} ({val_ref:.1f})")

    if log_scale:
        ax.set_yscale("log")
    ax.set_title(titre or f"Convergence médiane — {probleme}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Nombre d'évaluations")
    ax.set_ylabel("Meilleure valeur" + (" (log)" if log_scale else ""))
    ax.grid(True, which="both", linestyle="--", alpha=0.45)
    ax.legend(fontsize=9)

    if fig_creee:
        plt.tight_layout()
        return _sauvegarder_ou_retourner(fig, save_path)
    return fig


def tracer_grille_convergences(
    df: pd.DataFrame,
    problemes: Optional[Sequence[str]] = None,
    titre: Optional[str] = None,
    save_path: Optional[str] = None,
    log_scale: bool = True,
    ncols: int = 3,
) -> plt.Figure:
    """Trace une grille de courbes de convergence médianes avec quartiles."""
    liste_probs = list(problemes) if problemes is not None else list(dict.fromkeys(df["probleme"].tolist()))
    n_probs = len(liste_probs)
    if n_probs == 0:
        raise ValueError("Aucun problème à tracer.")

    cols = min(ncols, n_probs)
    rows = int(np.ceil(n_probs / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 4.4 * rows), squeeze=False)
    axes_flat = axes.ravel()

    for idx, prob in enumerate(liste_probs):
        tracer_courbes_convergence(df, prob, ax=axes_flat[idx], titre=prob, log_scale=log_scale)

    for j in range(n_probs, len(axes_flat)):
        axes_flat[j].set_visible(False)

    if titre:
        fig.suptitle(titre, fontsize=13, fontweight="bold")
    plt.tight_layout()
    return _sauvegarder_ou_retourner(fig, save_path)


def tracer_boxplots(
    df: pd.DataFrame,
    problemes: Optional[Sequence[str]] = None,
    titre: Optional[str] = None,
    save_path: Optional[str] = None,
    log_scale: bool = True,
    ncols: int = 3,
) -> plt.Figure:
    """Trace les boxplots comparatifs de `meilleure_valeur` par algorithme et problème."""
    liste_probs = list(problemes) if problemes is not None else list(dict.fromkeys(df["probleme"].tolist()))
    n_probs = len(liste_probs)
    if n_probs == 0:
        raise ValueError("Aucun problème à tracer.")

    cols = min(ncols, n_probs)
    rows = int(np.ceil(n_probs / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.2 * rows), squeeze=False)
    axes_flat = axes.ravel()

    for idx, prob in enumerate(liste_probs):
        ax = axes_flat[idx]
        sous_df = df[df["probleme"] == prob]
        algos = list(dict.fromkeys(sous_df["algo"].tolist()))
        donnees = []
        for a in algos:
            vals = sous_df[sous_df["algo"] == a]["meilleure_valeur"].to_numpy(dtype=float)
            if log_scale:
                vals = np.maximum(vals, 1e-12)
            donnees.append(vals)

        _styliser_boxplot(ax, donnees, algos)

        if log_scale:
            ax.set_yscale("log")
        ax.set_title(prob, fontsize=11, fontweight="bold")
        ax.set_ylabel("Fitness finale" + (" (log)" if log_scale else ""))
        ax.grid(True, axis="y", linestyle="--", alpha=0.45)

    for j in range(n_probs, len(axes_flat)):
        axes_flat[j].set_visible(False)

    if titre:
        fig.suptitle(titre, fontsize=13, fontweight="bold")
    plt.tight_layout()
    return _sauvegarder_ou_retourner(fig, save_path)


def tracer_tsp_comparaison(
    df_tsp: pd.DataFrame,
    references_ppv: Dict[str, float],
    titre: Optional[str] = None,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Trace pour une ou plusieurs instances TSP (ex. 20 et 50 villes) :
    - Ligne 1 : courbes de convergence médianes avec quartiles + ligne Plus Proche Voisin.
    - Ligne 2 : boxplots des longueurs finales.
    """
    probs = list(dict.fromkeys(df_tsp["probleme"].tolist()))
    n_probs = len(probs)
    if n_probs == 0:
        raise ValueError("df_tsp est vide.")

    fig, axes = plt.subplots(2, n_probs, figsize=(6.2 * n_probs, 8.5), squeeze=False)

    for col, prob in enumerate(probs):
        ref_val = references_ppv.get(prob)
        ref_tuple = (ref_val, "Plus Proche Voisin") if ref_val is not None else None
        tracer_courbes_convergence(
            df_tsp,
            prob,
            ax=axes[0, col],
            titre=f"Convergence — {prob}",
            log_scale=False,
            reference_line=ref_tuple,
        )
        axes[0, col].set_ylabel("Longueur du tour")

        ax_box = axes[1, col]
        sous_df = df_tsp[df_tsp["probleme"] == prob]
        algos = list(dict.fromkeys(sous_df["algo"].tolist()))
        donnees = [sous_df[sous_df["algo"] == a]["meilleure_valeur"].to_numpy(dtype=float) for a in algos]
        _styliser_boxplot(ax_box, donnees, algos)
        if ref_val is not None:
            ax_box.axhline(ref_val, color="#555555", linestyle="--", lw=1.5, label=f"PPV ({ref_val:.1f})")
            ax_box.legend(fontsize=9)
        ax_box.set_title(f"Distribution — {prob}", fontsize=11, fontweight="bold")
        ax_box.set_ylabel("Longueur finale du tour")
        ax_box.grid(True, axis="y", linestyle="--", alpha=0.45)

    if titre:
        fig.suptitle(titre, fontsize=13, fontweight="bold")
    plt.tight_layout()
    return _sauvegarder_ou_retourner(fig, save_path)


def tracer_sensibilite(
    df_sens: pd.DataFrame,
    titre: Optional[str] = None,
    save_path: Optional[str] = None,
    log_scale: bool = True,
    reference_line: Optional[Tuple[float, str]] = None,
) -> plt.Figure:
    """
    Trace une étude de sensibilité issue de `etude_sensibilite` :
    - Gauche : courbes de convergence médianes par configuration.
    - Droite : boxplot des valeurs finales par configuration.
    """
    if df_sens.empty:
        raise ValueError("df_sens est vide.")

    fig, (ax_conv, ax_box) = plt.subplots(1, 2, figsize=(13, 4.8))
    configs = list(dict.fromkeys(df_sens["configuration"].tolist()))
    donnees_box = []

    for idx, cfg in enumerate(configs):
        groupe = df_sens[df_sens["configuration"] == cfg]
        mat = _matrice_historiques(groupe["historique_convergence"].tolist())
        mediane = np.median(mat, axis=0)
        q25 = np.percentile(mat, 25, axis=0)
        q75 = np.percentile(mat, 75, axis=0)
        vals = groupe["meilleure_valeur"].to_numpy(dtype=float)

        if log_scale:
            # Plancher à 1e-12 pour éviter log10(0) lorsque l'optimum exact est atteint.
            mediane = np.maximum(mediane, 1e-12)
            q25 = np.maximum(q25, 1e-12)
            q75 = np.maximum(q75, 1e-12)
            vals = np.maximum(vals, 1e-12)

        couleur = COULEURS_DEFAUT[idx % len(COULEURS_DEFAUT)]
        evals_x = np.arange(1, len(mediane) + 1)
        ax_conv.plot(evals_x, mediane, label=f"{cfg} (méd: {mediane[-1]:.2e})", color=couleur, lw=2)
        ax_conv.fill_between(evals_x, q25, q75, color=couleur, alpha=0.14)
        donnees_box.append(vals)

    if reference_line is not None:
        val_ref, label_ref = reference_line
        ax_conv.axhline(val_ref, color="#555555", linestyle="--", lw=1.5, label=f"{label_ref} ({val_ref:.1f})")
        ax_box.axhline(val_ref, color="#555555", linestyle="--", lw=1.5)

    if log_scale:
        ax_conv.set_yscale("log")
        ax_box.set_yscale("log")

    ax_conv.set_title("Convergence médiane par configuration", fontsize=11, fontweight="bold")
    ax_conv.set_xlabel("Évaluations")
    ax_conv.set_ylabel("Meilleure valeur" + (" (log)" if log_scale else ""))
    ax_conv.grid(True, which="both", linestyle="--", alpha=0.45)
    ax_conv.legend(fontsize=8.5)

    bp = ax_box.boxplot(donnees_box, tick_labels=configs, patch_artist=True, showfliers=True)
    for idx, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(COULEURS_DEFAUT[idx % len(COULEURS_DEFAUT)])
        patch.set_alpha(0.55)
    for med in bp["medians"]:
        med.set_color("black")
        med.set_linewidth(1.8)
    ax_box.set_title("Distribution finale par configuration", fontsize=11, fontweight="bold")
    ax_box.set_ylabel("Valeur finale" + (" (log)" if log_scale else ""))
    ax_box.tick_params(axis="x", rotation=18)
    ax_box.grid(True, axis="y", linestyle="--", alpha=0.45)

    if titre:
        fig.suptitle(titre, fontsize=13, fontweight="bold")
    plt.tight_layout()
    return _sauvegarder_ou_retourner(fig, save_path)
