import matplotlib.pyplot as plt
import pandas as pd


def module_distribution(module_assignments: pd.DataFrame) -> None:
    """Plot how many genes are assigned to 1, 2, 3, … modules.

    Parameters
    ----------
    module_assignments
        DataFrame with columns ``Gene`` and ``Module``

    """
    # check input
    if not isinstance(module_assignments, pd.DataFrame) or not {"Gene", "Module"} <= set(module_assignments.columns):
        raise TypeError(
            "`module_assignments` must be a DataFrame with columns 'Gene' and 'Module', "
        )

    # count # of modules per gene
    module_counts = module_assignments.groupby("Gene")["Module"].nunique()

    # count how many genes fall into each category (#modules = 1, 2, 3, ...)
    count_dist = module_counts.value_counts().sort_index()

    # plot
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(count_dist.index, count_dist.values, edgecolor="black")

    # label each bar with the count
    ax.bar_label(bars, fontsize=10)

    # labels and title
    ax.set_xlabel("Number of Modules Assigned to Gene")
    ax.set_ylabel("Number of Genes")
    ax.set_title("Distribution of Module Assignments")
    ax.set_xticks(count_dist.index)
    fig.tight_layout()
    plt.show()
