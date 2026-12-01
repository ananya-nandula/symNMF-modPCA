# symnmf-modpca

Construct overlapping gene modules, and build a PCA-based
cell representation from them. `symnmf-modpca` follows [scanpy](https://scanpy.readthedocs.io)
conventions and works directly on `AnnData` objects.

## Overview

Symnmf-modpca creates overlapping gene modules, and computes a PC representation from these modules to use in downstream analysis (neighbors, clustering, etc). We compute PCA individually within modules to boost signal from underrepresented gene programs/rare cell types in targeted spatial transcriptomics panels. 

1. **Local correlations.** Run Hotspot (DeTomaso & Yosef, 2021) to find genes with
   significant autocorrelation on a cell-cell graph (expression-based or spatial) and
   compute the local correlations between them.
2. **Symmetric NMF.** Factorize the local correlation matrix with symmetric non-negative
   matrix factorization to get a genes × modules loading matrix `W`.
3. **Module assignment.** Assign each gene to the smallest set of modules that covers a
   fraction `alpha` of its cumulative loadings. Higher `alpha` allows more pleiotropic genes (genes in
   several modules).
4. **modPCA.** Run PCA within each module and concatenate the module PCs into one cell
   representation, which can be used for neighbors, clustering and UMAP.

## Installation

```bash
pip install symnmf-modpca
```

### GPU (optional)

To run Hotspot on a GPU (`run_hotspot(..., use_gpu=True)`), you need an NVIDIA GPU
and the CuPy build that matches your CUDA version. Check your CUDA version with
`nvidia-smi`, then install the matching CuPy package. 



## Usage

See the [demo notebook](https://github.com/ananya-nandula/symNMF-modPCA/blob/main/demo/example_notebook.ipynb)
for a full walkthrough.



## Acknowledgements

- **Hotspot:** DeTomaso, D. & Yosef, N. Hotspot identifies informative gene modules across
  modalities of single-cell genomics. *Cell Systems* 12, 446–456 (2021). This package
  includes a modified copy of [Hotspot](https://github.com/YosefLab/Hotspot) (MIT License)
  with an optional GPU implementation.
- **Symmetric NMF:** Kuang, D., Ding, C. & Park, H. Symmetric nonnegative matrix
  factorization for graph clustering. *SIAM International Conference on Data Mining* (2012).
  The Python implementation is adapted from
  [symmetric-nmf](https://github.com/kushalkolar/symmetric-nmf) by Kushal Kolar (MIT License),
  and its non-negative least squares solver from
  [nonnegfac-python](https://github.com/kimjingu/nonnegfac-python) (BSD-3-Clause, © Nokia Corporation).

## License

MIT. See [LICENSE](https://github.com/ananya-nandula/symNMF-modPCA/blob/main/LICENSE).
