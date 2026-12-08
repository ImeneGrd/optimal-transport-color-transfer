"""Fonctions fournies pour le TP (ne pas modifier).

Les images sont manipulées sous forme de tableaux (N, 3) de pixels, soit en RGB dans [0, 1],
soit dans l'espace lαβ de Ruderman (celui de Reinhard et al.), dans lequel on fait tous les calculs.
"""
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy.cluster.vq import kmeans2
from scipy.stats import spearmanr

# --- Espace lαβ -------------------------------------------------------------------------------
_RGB2LMS = np.array([[0.3811, 0.5783, 0.0402], [0.1967, 0.7244, 0.0782], [0.0241, 0.1288, 0.8444]])
_LMS2RGB = np.linalg.inv(_RGB2LMS)
_LMS2LAB = np.diag([1 / np.sqrt(3), 1 / np.sqrt(6), 1 / np.sqrt(2)]) @ np.array([[1, 1, 1], [1, 1, -2], [1, -1, 0]], float)
_LAB2LMS = np.linalg.inv(_LMS2LAB)


def rgb_to_lab(rgb):
    """(N, 3) RGB dans [0, 1] -> (N, 3) lαβ."""
    return np.log10(np.maximum(rgb @ _RGB2LMS.T, 1e-4)) @ _LMS2LAB.T


def lab_to_rgb(lab):
    """(N, 3) lαβ -> (N, 3) RGB écrêté dans [0, 1]."""
    return np.clip((10.0 ** (lab @ _LAB2LMS.T)) @ _LMS2RGB.T, 0.0, 1.0)


# --- Entrées / sorties ----------------------------------------------------------------------------
def load_image(path, max_size=200):
    """Charge une image, la réduit (plus grand côté <= max_size) ; renvoie un tableau (h, w, 3) dans [0, 1]."""
    img = Image.open(path).convert("RGB")
    img.thumbnail((max_size, max_size), Image.LANCZOS)
    return np.asarray(img, dtype=np.float64) / 255.0


def to_pixels(img):
    """(h, w, 3) -> (h*w, 3)."""
    return img.reshape(-1, 3)


def from_lab(lab, shape):
    """Pixels lαβ (N, 3) -> image RGB de forme `shape` = (h, w, 3)."""
    return lab_to_rgb(lab).reshape(shape)


def show(images, titles, save=None, figsize=None):
    """Affiche (et sauvegarde si `save`) une rangée d'images (h, w, 3) dans [0, 1]."""
    fig, axes = plt.subplots(1, len(images), figsize=figsize or (3.2 * len(images), 3.2), squeeze=False)
    for ax, im, t in zip(axes[0], images, titles):
        ax.imshow(np.clip(im, 0, 1)); ax.set_title(t, fontsize=10); ax.axis("off")
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=120)
    plt.show()


def plot_channels(X, Y, Z, save=None):
    """Histogrammes des trois canaux lαβ : contenu X (bleu), style Y (orange), résultat Z (vert)."""
    names = ["l", "α", "β"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.8))
    for k, ax in enumerate(axes):
        for P, c, lab in ((X, "#1f77b4", "contenu"), (Y, "#e0791a", "style"), (Z, "#2a9d4b", "résultat")):
            ax.hist(P[:, k], bins=60, density=True, histtype="step", color=c, label=lab, lw=1.6)
        ax.set_title(names[k]); ax.legend(fontsize=7)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=120)
    plt.show()


# --- Palette (k-means) --------------------------------------------------------------------------
def palette(X, k, seed=0):
    """Quantification k-means de X (N, 3). Renvoie (centres (k, 3), étiquettes (N,), poids (k,) de somme 1)."""
    centers, labels = kmeans2(X, k, minit="++", seed=seed)
    counts = np.bincount(labels, minlength=k).astype(float)
    keep = counts > 0                                    # k-means peut laisser des clusters vides
    remap = -np.ones(k, int); remap[keep] = np.arange(keep.sum())
    return centers[keep], remap[labels], counts[keep] / counts.sum()


# --- Évaluation -------------------------------------------------------------------------------
def sw2(X, Y, n_dirs=200, n_max=20000, seed=0):
    """Estimation de la distance de Wasserstein tranchée SW_2 (racine) entre deux nuages (N, 3) et (M, 3)."""
    rng = np.random.default_rng(seed)
    n = min(len(X), len(Y), n_max)
    X, Y = X[rng.choice(len(X), n, replace=False)], Y[rng.choice(len(Y), n, replace=False)]
    th = rng.normal(size=(n_dirs, 3)); th /= np.linalg.norm(th, axis=1, keepdims=True)
    return float(np.sqrt(np.mean((np.sort(X @ th.T, axis=0) - np.sort(Y @ th.T, axis=0)) ** 2)))


def structure(X, Z):
    """Corrélation de rang (Spearman) entre les luminances du contenu X et du résultat Z (1 = ordre des pixels conservé)."""
    return float(spearmanr(X[:, 0], Z[:, 0]).statistic)
