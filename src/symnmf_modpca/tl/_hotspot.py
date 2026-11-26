import logging

logger = logging.getLogger(__name__)


def run_hotspot(
    adata,
    distances_obsp_key="distances",
    layer_key=None,
    model="danb",
    umi_counts_obs_key=None,
    n_neighbors=30,
    weighted_graph=False,
    fdr_threshold=0.05,
    use_gpu=False,
    jobs=1,
):
    """Compute gene-gene local correlations with Hotspot.

    Builds a cell-cell KNN graph, keeps genes with significant 
    autocorrelation based on the graph, and computes pairwise local correlations between
    them. 

    Uses a modified copy of Hotspot (DeTomaso & Yosef, 2021) bundled with this
    package, with an optional GPU implementation.

    Parameters
    ----------
    adata
        Annotated data matrix (cells × genes).
    distances_obsp_key
        Key in ``adata.obsp`` with cell-cell distances used to build the KNN
        graph, e.g. ``"distances"`` from :func:`scanpy.pp.neighbors` or
        ``"spatial_distances"`` from :func:`squidpy.gr.spatial_neighbors`.
    layer_key
        Key in ``adata.layers`` with the count data. If ``None``, uses
        ``adata.X``. Choice of layer_key should match choice of null model parameter for gene expression. 
        
    model
        Null model for gene expression:

        - ``"danb"``: depth-adjusted negative binomial
        - ``"bernoulli"``: probability of detection
        - ``"normal"``: depth-adjusted normal
        - ``"none"``: assumes the data are already standardized
    umi_counts_obs_key
        Key in ``adata.obs`` with total UMI counts per cell, used as a size
        factor. If ``None``, the sum over genes in the count matrix is used.
    n_neighbors
        Number of neighbors per cell in the KNN graph.
    weighted_graph
        Whether to weight graph edges by distance.
    fdr_threshold
        Genes with an autocorrelation FDR below this value are kept for the
        local correlation step.
    use_gpu
        Run Hotspot on the GPU. Requires an NVIDIA GPU and the CuPy build
        that matches your CUDA version, e.g. ``pip install cupy-cuda12x``
        for CUDA 12 or ``pip install cupy-cuda13x`` for CUDA 13.
    jobs
        Number of parallel jobs for CPU computation.

    Returns
    -------
    Genes × genes DataFrame of local correlation Z-scores for the genes that
    passed ``fdr_threshold``, with gene names as index and columns.

  
    """
    from .._vendor.hotspot import Hotspot

    hs = Hotspot(
        adata,
        layer_key=layer_key,
        model=model,
        distances_obsp_key=distances_obsp_key,
        umi_counts_obs_key=umi_counts_obs_key,
        use_gpu=use_gpu,
    )
    hs.create_knn_graph(weighted_graph=weighted_graph, n_neighbors=n_neighbors)

    logger.info("Computing autocorrelations")
    hs_results = hs.compute_autocorrelations(jobs=jobs)

    passed = hs_results.FDR < fdr_threshold
    hs_genes = hs_results.index[passed]
    failed_genes = hs_results.index[~passed]
    logger.info(
        "%d of %d genes passed the autocorrelation FDR threshold (%s)",
        len(hs_genes), len(hs_results), fdr_threshold,
    )
    if len(failed_genes) > 0:
        logger.info(
            "Genes that did not pass the threshold: %s", ", ".join(failed_genes)
        )

    logger.info("Computing local correlations")
    local_correlations = hs.compute_local_correlations(hs_genes, jobs=jobs)

    return local_correlations
