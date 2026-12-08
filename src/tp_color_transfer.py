"""TP : transfert de couleur par transport optimal.

Complétez les fonctions marquées « À COMPLÉTER ». Lancez ensuite :  python tp_color_transfer.py
Tous les calculs se font sur des pixels (N, 3) exprimés en lαβ (voir utils.py).
"""
import time

import matplotlib.pyplot as plt

import numpy as np
import ot                                  # POT : Python Optimal Transport
from scipy.spatial.distance import cdist

from utils import (from_lab, load_image, palette, plot_channels, rgb_to_lab, show, structure, sw2,
                   to_pixels)


# ---------------------------------------------------------------------------------------------
# Partie 1 : Reinhard (gaussiennes)
# ---------------------------------------------------------------------------------------------
def reinhard(X, Y):
    """Transfère la moyenne et l'écart-type de Y (style) à X (contenu), canal par canal.

    X : (N, 3) pixels du contenu ; Y : (M, 3) pixels du style. Renvoie Z de forme (N, 3).
    Indication : la carte de Monge entre N(m1, s1^2) et N(m2, s2^2) est T(x) = m2 + s2/s1 (x - m1).
    """
    X_mean = np.mean(X, axis=0)
    Y_mean = np.mean(Y, axis=0)

    X_std = np.std(X, axis=0)
    Y_std = np.std(Y, axis=0)

    X_std = np.where(X_std == 0, 1, X_std)

    return Y_mean + ( Y_std / X_std ) * ( X - X_mean )


# ---------------------------------------------------------------------------------------------
# Partie 2 : transport 1D et histogram matching
# ---------------------------------------------------------------------------------------------
def match_1d(x, y):
    """Transport optimal 1D de la distribution empirique de x (n,) vers celle de y (m,), n != m possible.

    Renvoie t (n,) tel que t[i] est l'image de x[i].
    Indication : T = Q_y o F_x. Le rang de x[i] donne F_x(x[i]) ; Q_y s'obtient avec y trié et np.interp
    (ou np.quantile). Aucune boucle Python n'est nécessaire.
    """
    x_sorted = x[np.argsort(x)]
    y_sorted = np.sort(y)

    values, starts, counts = np.unique(x_sorted, return_index=True, return_counts=True) # on identifie les val uniques

    ranks = np.interp(x, values, starts + (counts - 1) / 2)

    quantiles_x = (ranks + 0.5) / len(x)             # fct de répartition de x
    quantiles_y = (np.arange(len(y)) + 0.5) / len(y) # fct de quatile de y

    # T(x) = Q_y(F_X(x))
    return np.interp(quantiles_x, quantiles_y, y_sorted)


def channelwise(X, Y):
    """Histogram matching indépendant sur chacun des trois canaux lαβ."""
    # on applique le transport 1D au trois canaux et on regroupe des canaux transformés dans un tablean (N,3)
    return np.column_stack([
        match_1d(X[:, k], Y[:, k])
        for k in range(3)
    ])
    

# ---------------------------------------------------------------------------------------------
# Partie 3 : sliced optimal transport (Pitié et al. 2007 ; Bonneel et al. 2015)
# ---------------------------------------------------------------------------------------------
def sliced_transfer(X, Y, n_iter=30, n_dirs=3, seed=0):
    """Descente de gradient stochastique sur SW_2^2(X, Y). Renvoie (Z, historique de SW_2).

    À chaque itération : tirer `n_dirs` directions theta (vecteurs unitaires de R^3), et pour chacune
    projeter Z et Y sur theta, calculer le transport 1D (match_1d) de la projection de Z vers celle de Y,
    puis déplacer les points :  Z <- Z + (3 / n_dirs) * sum_l (t_l - p_l) theta_l,  où p_l = Z @ theta_l.
    Pour que l'historique soit comparable d'une itération à l'autre, mesurez sw2(Z, Y) à chaque
    itération (déjà fourni dans utils.py).
    Indication : pour des directions orthonormées, utilisez np.linalg.qr sur une matrice 3x3 aléatoire.
    """
    rng = np.random.default_rng(seed)

    Z = X.copy()
    history = []

    for i in range(n_iter):
        if n_dirs <= 3: # on tire les directions de projection
            Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            directions = Q.T[:n_dirs]
        else:
            directions = rng.normal(size=(n_dirs, 3))
            directions /= np.linalg.norm(directions, axis=1, keepdims=True)

        displacement = np.zeros_like(Z)
        for theta in directions:
            # on projette les distrib sur theta
            p      = Z @ theta
            y_proj = Y @ theta

            # transport opt 1d des projections
            t = match_1d(p, y_proj)

            displacement += np.outer(t - p, theta)

        # on maj les pixels
        Z += (3 / n_dirs) * displacement
        history.append(sw2(Z, Y)) # distance au style

    return Z, history


# ---------------------------------------------------------------------------------------------
# Partie 4 : transport optimal exact entre palettes (k-means + POT)
# ---------------------------------------------------------------------------------------------
def palette_ot(X, Y, k=64, seed=0):
    """Transport optimal discret (exact) entre les palettes de X et de Y, étendu à tous les pixels.

    1. (C, labels, a) = palette(X, k) et (D, _, b) = palette(Y, k) : centres, étiquettes, masses.
    2. Matrice de coûts M[i, j] = ||C_i - D_j||^2 (cdist avec 'sqeuclidean'), puis plan G = ot.emd(a, b, M).
    3. Projection barycentrique : T_i = (G[i, :] @ D) / a[i]  (image du centre C_i).
    4. Chaque pixel x de la classe i est déplacé comme son centre : Z = x + (T_i - C_i).
    Renvoie Z (N, 3).
    """
    # on extrait les palettes avec kmeans
    C, labels, a = palette(X, k, seed=seed)
    D,      _, b = palette(Y, k, seed=seed)

    # mat de couts
    M = cdist(C, D, metric="sqeuclidean")

    # plan de transport opt
    G = ot.emd(a, b, M)

    assert np.allclose(G.sum(axis=1), a)
    T = (G @ D) / a[:, None]

    return X + (T - C)[labels] # on déplace les pixels en fct de leur classe


# ---------------------------------------------------------------------------------------------
# Partie Bonus B1 : déplacement lissé
# ---------------------------------------------------------------------------------------------
def palette_ot_smooth(X, Y, k=64, h=0.1, seed=0):
    C, _, a = palette(X, k, seed=seed)
    D, _, b = palette(Y, k, seed=seed)

    M = cdist(C, D, metric="sqeuclidean")
    G = ot.emd(a, b, M)

    T = (G @ D) / a[:, None]

    # dist entre chaque pixel et chaque centre
    distances = cdist(X, C, metric="sqeuclidean")
    # on retire les toutes petites valeurs, pour éviter la division par 0 pour des valeurs de h trop petites
    distances -= distances.min(axis=1, keepdims=True)

    # calcul et normalisation des poids
    weights = np.exp(-distances / (2 * h**2))
    weights /= weights.sum(axis=1, keepdims=True)

    return X + weights @ (T - C)


# ---------------------------------------------------------------------------------------------
# Programme principal : comparaison des méthodes
# ---------------------------------------------------------------------------------------------
METHODS = {
    "Reinhard": reinhard,
    "1D par canal": channelwise,
    "Sliced OT": lambda X, Y: sliced_transfer(X, Y)[0],
    "OT palettes": palette_ot,
}

if __name__ == "__main__":
    # ---  Transport 1D & Histogram matching --- #
    x = np.array([4., 1., 3., 1.])
    assert np.allclose(match_1d(x, x), x)

    content = load_image("data/content.png")
    style = load_image("data/style.png")

    X, Y = rgb_to_lab(to_pixels(content)), rgb_to_lab(to_pixels(style))
    
    print(f"{'méthode':<14}{'temps (s)':>10}{'SW2 au style':>14}{'structure':>11}")
    print(f"{'(avant)':<14}{'-':>10}{sw2(X, Y):>14.4f}{1.0:>11.3f}")
    
    results = {}
    
    for name, f in METHODS.items():
        try:
            t0 = time.time(); Z = f(X, Y); dt = time.time() - t0
        except NotImplementedError:
            continue
        results[name] = Z
        print(f"{name:<14}{dt:>10.2f}{sw2(Z, Y):>14.4f}{structure(X, Z):>11.3f}")
    
    # --- Histogrammes --- #
    if "Reinhard" in results:
        plot_channels(X, Y, results["Reinhard"], save="histogrammes_reinhard.png")
    if "1D par canal" in results:
        plot_channels(X, Y, results["1D par canal"], save="histogrammes_channelwise.png")

    if results:
        show([content, style] + [from_lab(Z, content.shape) for Z in results.values()],
             ["contenu", "style"] + list(results), save="comparaison.png")

    # --- Comparaison de la convergence pour L = 1 et L = 3 --- #
    _, history_3 = sliced_transfer(X, Y, n_dirs=3)
    _, history_1 = sliced_transfer(X, Y, n_dirs=1)

    plt.figure()
    plt.plot(history_3, label="L = 3")
    plt.plot(history_1, label="L = 1")
    plt.xlabel("Iterations")
    plt.ylabel("SW2")
    plt.title("Convergence de Sliced OT")
    plt.legend()
    plt.yscale("log")
    plt.savefig("convergence_sliced_ot.png")
    plt.show()

    # --- Influence de la taille des palettes --- #
    palette_results = {}

    print("\nComparaison des tailles de plattes")
    print(f"{'k':>5}{'temps (s)':>12}{'SW2':>12}{'structure':>12}")

    for k in [8, 16, 64, 256]:
        t0 = time.time()
        Z = palette_ot(X, Y, k=k)
        dt = time.time() - t0

        palette_results[k] = Z
        print(f"{k:>5}{dt:>12.4f}{sw2(Z, Y):>12.4f}{structure(X, Z):>12.3f}")

    show(
        [content, style] + [from_lab(Z, content.shape) for Z in palette_results.values()],
        ["Contenu", "Style"] + [f"k = {k}" for k in palette_results],
        save="comparaison_palettes.png"
    )

    C, _, a = palette(X, 64)
    D, _, b = palette(Y, 64)
    G = ot.emd(a, b, cdist(C, D, metric="sqeuclidean"))

    plt.figure()
    plt.imshow(G, aspect="auto")
    plt.colorbar(label="Masse transportée")
    plt.xlabel("Centres du style")
    plt.ylabel("Centres du contenu")
    plt.title("Plan de transport opt (k = 64)")
    plt.savefig("plan_transport_opt.png")
    plt.show()

    # --- Bonus B1 : déplacement lissé --- #
    # Comparaison de OT palettes avec et sans lissage (SW2 + temps de calcul)
    smooth_results = {}
    h_values = [0.01, 0.025, 0.05, 0.1, 0.2, 0.5]
    sw2_values = []
    time_values = []
    structure_values = []

    print("\nComparaison des paramètres de lissage - Bonus B1")
    print(f"{'h':>8}{'temps (s)':>12}{'SW2':>12}{'structure':>12}")

    for h in h_values:
        t0 = time.time()
        Z = palette_ot_smooth(X, Y, k=64, h=h)
        dt = time.time() - t0
        score = sw2(Z, Y)
        struct = structure(X, Z)

        smooth_results[h] = Z
        sw2_values.append(score)
        time_values.append(dt)
        structure_values.append(struct)
        print(f"{h:>8}{dt:>12.4f}{score:>12.4f}{struct:>12.3f}")

    # référence : OT palettes sans lissage
    t0 = time.time()
    Z_ref = palette_ot(X, Y, k=64)
    dt_ref = time.time() - t0
    sw2_ref = sw2(Z_ref, Y)
    structure_ref = structure(X, Z_ref)
    print(f"{'Sans':>8}{dt_ref:>12.4f}{sw2_ref:>12.4f}{structure_ref:>12.3f}")

    # SW2
    plt.figure()
    plt.plot(h_values, sw2_values, marker='o', label="Avec lissage")
    plt.axhline(sw2_ref, linestyle='--', label="Sans lissage")
    plt.xlabel("Paramètre de lissage h")
    plt.ylabel("SW2")
    plt.title("Influence du lissage sur la fidélité au style")
    plt.legend()
    plt.grid()
    plt.savefig("comparaison_lissage_sw2.png")
    plt.show()

    # temps de calcul
    plt.figure()
    plt.plot(h_values, time_values, marker='o', label="Avec lissage")
    plt.axhline(dt_ref, linestyle='--', label="Sans lissage")
    plt.xlabel("Paramètre de lissage h")
    plt.ylabel("Temps (s)")
    plt.title("Influence du lissage sur le temps de calcul")
    plt.legend()
    plt.grid()
    plt.savefig("comparaison_lissage_temps.png")
    plt.show()

    # --- Génération des images pour le rapport --- #

    # --- Comparaison des méthodes --- #
    images = [content, style] + [ from_lab(Z, content.shape) for Z in results.values() ]
    titles = ["Contenu", "Style"] + list(results)

    fig, axes = plt.subplots(2, 3, figsize=(12, 6))

    for ax, img, title in zip(axes.flat, images, titles):
        ax.imshow(img)
        ax.set_title(title)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig("comparaison_grille.png", dpi=200, bbox_inches="tight")

    # --- Comparaison des palettes --- #
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))

    for ax, (k, Z) in zip(axes.flat, palette_results.items()):
        ax.imshow(from_lab(Z, content.shape))
        ax.set_title(f"k = {k}")
        ax.axis("off")

    fig.tight_layout()
    fig.savefig("comparaison_palettes_grille.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # --- Comparaison des valeurs de h pour la question bonus B1 --- #
    fig, axes = plt.subplots(3, 2, figsize=(10, 8))

    for ax, (h, Z) in zip(axes.flat, smooth_results.items()):
        ax.imshow(from_lab(Z, content.shape))
        ax.set_title(f"h = {h}")
        ax.axis("off")

    fig.tight_layout()
    fig.savefig("comparaison_lissage.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
