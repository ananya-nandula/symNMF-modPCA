# Vendored from https://github.com/YosefLab/Hotspot (hotspotsc 1.1.3, commit f985599)
# MIT License, Copyright (c) 2020 David DeTomaso. See LICENSE in this folder.
#
# Local modifications:
#   - hotspot.py, local_stats.py, local_stats_pairs.py: GPU path for
#     compute_local_correlations and related changes.
#   - Removed module creation/scoring and plotting (modules.py, plots.py,
#     sim_data.py, Hotspot.create_modules, calculate_module_scores,
#     plot_local_correlations); symnmf_modpca only needs Hotspot up to
#     compute_local_correlations.

from .hotspot import Hotspot
from .gpu import is_gpu_available

__version__ = "1.1.3+symnmf_modpca"
