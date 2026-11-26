import logging

import numpy as np
import pandas as pd
import scanpy as sc

logger = logging.getLogger(__name__)


def modpca(adata, module_assignments, key, variance_threshold=0.70, layer=None):
    """Run PCA within each gene module and concatenate the module PCs.

    For each module, PCA is run on the module's genes at full rank, and the
    smallest number of PCs that explain ``variance_threshold`` of the variance
    are kept. The kept PCs from every
    module are concatenated into one cell representation.

    ``adata`` is modified in place.

    Parameters
    ----------
    adata
        Annotated data matrix. 
    module_assignments
        DataFrame with columns ``Gene`` and ``Module``. Every gene must be in ``adata.var_names``, and
        every module must have at least 2 genes.
    key
        Name used for the keys the results are stored under. Use different
        keys to keep results from different module assignments (e.g.
        different ``alpha`` values).
    variance_threshold
        Fraction of variance each module's kept PCs should explain.
    layer
        Layer to run PCA on. If ``None``, uses ``adata.X``.

    Returns
    -------
    Nothing. Adds the following to ``adata``:

    ``adata.obsm[f"X_pcs_{key}"]``
        Cells × PCs matrix of the concatenated module PCs.
    ``adata.varm[f"PCs_{key}"]``
        Genes × PCs loadings. Genes outside a module have loading 0 on its PCs.
    ``adata.uns[f"X_pc_names_{key}"]``
        PC names, e.g. ``"M3_PC1"`` for the first PC of module 3.


    """
    # check to make sure every module has at least 2 genes
    genes_per_module = module_assignments.groupby("Module")["Gene"].nunique()
    small_modules = genes_per_module.index[genes_per_module < 2]
    if len(small_modules) > 0:
        raise ValueError(
            f"Modules {', '.join(map(str, small_modules))} have fewer than 2 genes. "
            "Try fewer modules in `run_symnmf` or a higher `alpha` in `assign_modules`."
        )

    # ensure every gene in module_assignments appears in adata
    missing = pd.Index(module_assignments["Gene"].unique()).difference(adata.var_names)
    if len(missing) > 0:
        raise ValueError(
            f"{len(missing)} genes in `module_assignments` are not in `adata.var_names`: "
        )

    pcs_by_module = []
    pc_loading_list = []

    for i in sorted(module_assignments['Module'].unique()):
        genes_k = module_assignments.loc[module_assignments['Module'] == i, "Gene"].drop_duplicates()
        adata_k = adata[:, adata.var_names.isin(genes_k)].copy()

        # full rank: as many PCs as this module's gene count allows
        max_comps = min(adata_k.n_obs - 1, adata_k.n_vars - 1)

        # Run PCA with full rank
        sc.tl.pca(adata_k, n_comps=max_comps, svd_solver='arpack', zero_center=True, layer=layer)

        # Compute cumulative explained variance
        explained = adata_k.uns['pca']['variance_ratio']
        cumsum = np.cumsum(explained)
        # if all PCs explain less than variance_threshold, keep all of them
        n_comps = min(np.searchsorted(cumsum, variance_threshold) + 1, max_comps)

        logger.debug(
            "Keeping %d components for module %s (%.1f%% variance)",
            n_comps, i, 100 * cumsum[n_comps - 1],
        )

        pcs_k = adata_k.obsm["X_pca"][:, :n_comps].astype(np.float32, copy=False)
        pcs_by_module.append(pcs_k)

        #save loadings for pcs

        Lk = adata_k.varm["PCs"][:, :n_comps].astype(np.float32, copy=False)
        df = pd.DataFrame(
            Lk,
            index=adata_k.var_names,
            columns=[f"M{i}_PC{j+1}" for j in range(n_comps)]
        ).reindex(adata.var_names, fill_value=0.0)

        pc_loading_list.append(df)

    full_pcs = np.ascontiguousarray(np.hstack(pcs_by_module), dtype=np.float32)
    pc_loadings_df = pd.concat(pc_loading_list, axis=1)

    pc_names = list(pc_loadings_df.columns)

    # add to adata
    adata.obsm[f"X_pcs_{key}"] = full_pcs
    adata.varm[f"PCs_{key}"] = pc_loadings_df.to_numpy(dtype=np.float32)
    adata.uns[f"X_pc_names_{key}"] = pc_names

    logger.info(
        "Ran modPCA on %d modules: %d PCs total, stored in adata.obsm['X_pcs_%s']",
        len(pcs_by_module), full_pcs.shape[1], key,
    )
