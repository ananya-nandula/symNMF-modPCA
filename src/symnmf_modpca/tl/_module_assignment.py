import numpy as np
import pandas as pd


def assign_modules(W: pd.DataFrame, alpha: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign genes to modules from their symNMF loadings and compute pleiotropy scores.

    Each gene's squared loadings are normalized to sum to 1 and sorted from
    largest to smallest. A gene is assigned to the smallest set of top
    modules whose cumulative share reaches ``alpha``.

    Parameters
    ----------
    W
        Genes × modules loading matrix
    alpha
        Fraction of each gene's squared-loading mass that its assigned modules
        must cover, between 0 and 1. ``alpha=0`` assigns each gene only to its
        highest-loading module; larger values assign more genes to several
        modules.

    Returns
    -------
    module_assignments
        DataFrame with columns ``Gene`` and ``Module``, one row per
        gene–module pair.
    pleiotropy_scores
        DataFrame with columns ``Gene`` and ``Score``, sorted from most to
        least pleiotropic. Based on loadings matrix.


    """
    # check input type for W
    if not isinstance(W, pd.DataFrame):
        raise TypeError(
            f"`W` must be the DataFrame returned by `run_symnmf`, got {type(W).__name__}."
        )
    if not pd.api.types.is_integer_dtype(W.columns):
        raise TypeError(
            "`W` columns must be integer module numbers, as returned by `run_symnmf`. "
        )

    # check if there are any genes with all zero loadings
    # if there are, let the user know to remove these
    zero_genes = W.index[(W == 0).all(axis=1)]
    if len(zero_genes) > 0:
        raise ValueError(
            f"{len(zero_genes)} genes have all-zero loadings in W: {', '.join(map(str, zero_genes))}. "
            "Remove them from the local correlation matrix and rerun `run_symnmf`."
        )

    # check that alpha is between 0-1
    if not 0 <= alpha <= 1:
        raise ValueError(f"`alpha` must be between 0 and 1, got {alpha}.")

    

    # compute pleiotropy_scores from W and return as data frame
    W_sq = W ** 2
    
    scores = W_sq.apply(lambda row: _pleiotropy_score(row.to_numpy()), axis=1)
    scores = (scores - scores.min()) / (scores.max() - scores.min())
    pleiotropy_scores = (
        pd.DataFrame({"Gene": W.index, "Score": scores.to_numpy()})
        .sort_values("Score", ascending=False)
        .reset_index(drop=True)
    )

    # compute module assignment using cumulative sum logic
    # normalize with sum of squares
    row_sums = W_sq.sum(axis=1)
    W_norm = W_sq.div(row_sums, axis=0)

    # sort each row and take cumulative sum, and keep the top alpha of each row's cumulative mass
    for gene in W_norm.index:
        sorted_vals = W_norm.loc[gene].sort_values(ascending=False)
        cumsum = sorted_vals.cumsum()
        total = cumsum.iloc[-1]
        cutoff_n = (cumsum >= alpha * total).values.searchsorted(True) + 1
        cutoff_idx = sorted_vals.index[:cutoff_n]

        # set everything below cutoff to 0
        W_norm.loc[gene, ~W_norm.columns.isin(cutoff_idx)] = 0

    # use the kept elements to make module assignments
    assignments = []
    for gene in W_norm.index:
        for module in W_norm.columns:
            if W_norm.loc[gene, module] > 0:
                assignments.append({"Gene": gene, "Module": module})

    module_assignments = pd.DataFrame(assignments, columns=["Gene", "Module"])

    # return module_assignments, pleiotropy_scores
    return module_assignments, pleiotropy_scores


def _pleiotropy_score(x):
    """``n / (var + 1)`` over the non-zero entries of one gene's squared loadings."""
    nz = x[x != 0]
    var = float(np.var(nz, ddof=0))
    return float(nz.size) / (var + 1.0)
