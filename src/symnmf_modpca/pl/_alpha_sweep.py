from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..tl._module_assignment import assign_modules


def alpha_sweep(W: pd.DataFrame, alphas) -> None:
    """Plot how module overlap changes as ``alpha`` increases.

    For each ``alpha``, genes are assigned to modules with
    :func:`assign_modules` and the Jaccard similarity is computed between the
    gene sets of every pair of modules. The plot shows:

    - a violin per ``alpha`` of the non-zero pairwise Jaccard similarities
      (``n`` = number of module pairs that share at least one gene), and
    - a line with the fraction of module pairs that share at least one gene.



    Parameters
    ----------
    W
        Genes × modules loading matrix returned by :func:`run_symnmf`.
    alphas
        Values of ``alpha`` to compare, each between 0 and 1.
    """
    alphas = sorted(alphas)
    if len(alphas) == 0:
        raise ValueError("`alphas` must contain at least one value.")

    modules = list(W.columns)
    module_pairs = list(combinations(modules, 2))

    # compute pairwise jaccard similarity between modules at each alpha
    nonzero_jaccards = []
    fraction_overlapping = []
    for alpha in alphas:
        module_assignments, _ = assign_modules(W, alpha)
        genes_by_module = module_assignments.groupby("Module")["Gene"].apply(set)
        gene_sets = {m: genes_by_module.get(m, set()) for m in modules}

        jaccards = []
        for m1, m2 in module_pairs:
            a, b = gene_sets[m1], gene_sets[m2]
            union = len(a | b)
            jaccards.append(len(a & b) / union if union > 0 else 0.0)
        jaccards = np.array(jaccards)

        nonzero_jaccards.append(jaccards[jaccards > 0])
        fraction_overlapping.append((jaccards > 0).mean() if len(jaccards) else 0.0)

    # plot
    positions = np.arange(len(alphas))
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(alphas) + 2), 4.5))

    # violins of the non-zero jaccard values; a KDE needs at least 2 distinct
    # values, so plot the raw points when there are fewer
    for pos, values in zip(positions, nonzero_jaccards):
        if len(np.unique(values)) >= 2:
            parts = ax.violinplot(values, positions=[pos], widths=0.8)
            for body in parts["bodies"]:
                body.set_facecolor("#4C72B0")
                body.set_edgecolor("black")
                body.set_alpha(0.7)
            for key in ("cbars", "cmins", "cmaxes"):
                parts[key].set_color("black")
                parts[key].set_linewidth(1)
        elif len(values) > 0:
            ax.scatter(np.full(len(values), pos), values, color="#4C72B0", edgecolor="black", zorder=3)

    ax.set_xticks(positions)
    ax.set_xticklabels([f"{a:g}\n(n={len(v)})" for a, v in zip(alphas, nonzero_jaccards)])
    ax.set_xlabel("alpha")
    ax.set_ylabel("Pairwise module Jaccard similarity\n(non-zero pairs)")
    ax.set_ylim(bottom=0)

    # fraction of module pairs that share at least one gene
    ax2 = ax.twinx()
    ax2.plot(positions, fraction_overlapping, color="#DD8452", marker="o", linewidth=2)
    ax2.set_ylabel("Fraction of module pairs sharing genes", color="#DD8452")
    ax2.tick_params(axis="y", colors="#DD8452")
    ax2.set_ylim(0, 1.05)

    ax.set_title(f"Module overlap across alpha ({len(modules)} modules, {len(module_pairs)} pairs)")
    fig.tight_layout()
    plt.show()
