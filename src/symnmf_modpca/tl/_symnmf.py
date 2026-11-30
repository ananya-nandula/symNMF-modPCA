import logging
import warnings

import numpy as np
import pandas as pd

from .._core.symnmf import SymNMF

logger = logging.getLogger(__name__)


def run_symnmf(
    local_correlation_matrix: pd.DataFrame,
    n_modules: int,
    random_state: int = 50,
    max_iter: int = 10_000,
    tol: float = 1e-4,
) -> pd.DataFrame:
    
    """Run symmetric NMF on a gene-gene local correlation matrix.

    Negative correlations are clipped to 0 before factorization, since NMF
    requires a non-negative input.

    Parameters
    ----------
    local_correlation_matrix
        Square genes × genes local correlation matrix with gene names as both
        index and columns, e.g. the output of Hotspot
    n_modules
        Number of modules (rank of the factorization).
    random_state
        Seed for the random Dirichlet initialization of the loadings.
    max_iter
        Maximum number of symNMF iterations. Increase this if you get a
        warning that symNMF did not converge.
    tol
        Relative stopping tolerance for symNMF fitting. Smaller values give 
        more exact fit but take more iterations.

    Returns
    -------
    Genes × modules loading matrix W. The index holds the gene
    names  and the columns are the module numbers

    Notes
    -----
    The input matrix is divided by its max value before fitting, so that
    the magnitude of the matrix values do not impact the symnmf penalty term.
    The returned loadings are rescaled by the square root of the max,
    so that W @ W.T approximates the matrix at its original scale.
   
    """
    
    # check that local correlation matrix is a dataframe
    if not isinstance(local_correlation_matrix, pd.DataFrame):
        raise TypeError(
            "`local_correlation_matrix` must be a pandas DataFrame with gene "
            f"names as index and columns, got {type(local_correlation_matrix).__name__}."
        )
    # check that it is square and its rows and columns are the same genes in the same order
    n_rows, n_cols = local_correlation_matrix.shape
    if n_rows != n_cols:
        raise ValueError(
            f"`local_correlation_matrix` must be square, got shape {local_correlation_matrix.shape}."
        )
    if not local_correlation_matrix.index.equals(local_correlation_matrix.columns):
        raise ValueError(
            "`local_correlation_matrix` index and columns must be the same genes in the "
            "same order."
        )
    if not 1 <= n_modules <= n_rows:
        raise ValueError(f"`n_modules` must be between 1 and the number of genes ({n_rows}), got {n_modules}.")

    # check that max_iter is >= 1 and tol > 0
    if max_iter < 1:
        raise ValueError(f"`max_iter` must be at least 1, got {max_iter}")
    if tol <= 0:
        raise ValueError(f"`tol` must be greater than 0, got {tol}")

    # get gene names from local correlation matrix
    genes = local_correlation_matrix.index

    # clip the local correlation matrix
    logger.info("Clipping local correlation matrix")
    A = local_correlation_matrix.clip(lower=0).to_numpy(dtype=float)
    # scale input to max of 1 
    scale = A.max()

    # create initialization matrix
    rng = np.random.RandomState(random_state)
    dirichlet_concentration = 10
    init_matrix = rng.dirichlet(dirichlet_concentration * np.ones(n_modules), len(genes))

    # running symnmf
    logger.info("Running symNMF with %d modules on %d genes", n_modules, len(genes))
    snmf = SymNMF(n_modules, maxiter=max_iter, tol=tol)
    snmf.fit(A / scale, init_matrix)

    if snmf.converged_:
        logger.info("symNMF converged after %d iterations", snmf.n_iter_)
    else:
        warnings.warn(
            f"symNMF did not converge within {max_iter} iterations with tol = {tol}; Try increasing `max_iter` or loosening `tol`.",
            RuntimeWarning,
        )

    # return the matrix with gene names as index
    W = pd.DataFrame(
        snmf.W * np.sqrt(scale),
        index=pd.Index(genes, name="Gene"),
        columns=pd.Index(range(1, n_modules + 1), name="Module"),
    )
    return W
