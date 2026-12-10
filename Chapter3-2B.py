from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


INPUT_PATH = Path(__file__).with_name(
    "fastqc_per_base_sequence_quality_plot.tsv"
)
SAMPLE_LABELS = {
    "Border-Photoactivation-1": "TB1",
    "Border-Photoactivation-2": "TB2",
    "Border-Photoactivation-3": "TB3",
    "Central-Photoactivation-1": "TC1",
    "Central-Photoactivation-2": "TC2",
    "Central-Photoactivation-3": "TC3",
    "Entirely-Photoactivated-1": "C+1",
    "Entirely-Photoactivated-2": "C+2",
    "Entirely-Photoactivated-3": "C+3",
    "Control-1": "C-1",
    "Control-2": "C-2",
    "Control-3": "C-3",
}
SAMPLE_ORDER = [
    f"{group}{index}_{read}"
    for group in ("TC", "TB", "C+", "C-")
    for index in range(1, 4)
    for read in ("R1", "R2")
]


def main() -> None:
    data = pd.read_csv(INPUT_PATH, sep="\t")
    position_column = next(
        (column for column in ("Position (bp)", "Position") if column in data),
        None,
    )
    if position_column is None:
        raise ValueError(f"{INPUT_PATH} has no position column.")
    data = data.drop(columns=position_column)

    renamed_columns = {}
    for column in data.columns:
        sample, separator, read = column.rpartition("_")
        if separator and sample in SAMPLE_LABELS:
            renamed_columns[column] = f"{SAMPLE_LABELS[sample]}_{read}"

    data = data.rename(columns=renamed_columns)
    missing_samples = set(SAMPLE_ORDER) - set(data.columns)
    if missing_samples:
        raise ValueError(
            f"{INPUT_PATH} is missing sample columns: "
            f"{', '.join(sorted(missing_samples))}"
        )
    data = data[SAMPLE_ORDER]

    _, ax = plt.subplots(figsize=(len(SAMPLE_ORDER) * 0.35, 4))
    ax.boxplot(
        [data[sample].values for sample in SAMPLE_ORDER],
        positions=range(1, len(SAMPLE_ORDER) + 1),
        widths=0.6,
        patch_artist=True,
        showfliers=False,
        whiskerprops={"color": "black", "linewidth": 1.5},
        capprops={"color": "black", "linewidth": 1.5},
        medianprops={"color": "black", "linewidth": 2},
        boxprops={
            "facecolor": "lightgray",
            "edgecolor": "gray",
            "linewidth": 1.5,
            "alpha": 0.6,
        },
        zorder=1,
    )

    ax.grid(False)
    ax.set_xticks(range(1, len(SAMPLE_ORDER) + 1))
    ax.set_xticklabels(SAMPLE_ORDER, fontsize=8, rotation=90, ha="center")
    ax.tick_params(axis="y", labelsize=12)
    ax.set_ylabel("Phred Quality Score", fontsize=14)
    ax.set_title(
        "Per-base Phred quality score distribution per sample (R1 & R2)",
        fontsize=16,
    )
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
