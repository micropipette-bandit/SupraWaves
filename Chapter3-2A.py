from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


INPUT_PATH = Path(__file__).with_name(
    "fastqc_per_sequence_gc_content_plot.tsv"
)
GC_COLUMN = "% GC"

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


def main() -> None:
    data = pd.read_csv(INPUT_PATH, sep="\t")
    if GC_COLUMN not in data.columns:
        raise ValueError(f"{INPUT_PATH} must contain a {GC_COLUMN!r} column.")

    gc_bins = data.pop(GC_COLUMN)
    if data.empty:
        raise ValueError(f"{INPUT_PATH} contains no sample columns.")

    renamed_columns = {}
    for column in data.columns:
        sample, separator, read = column.rpartition("_")
        if separator and sample in SAMPLE_LABELS:
            renamed_columns[column] = f"{SAMPLE_LABELS[sample]}_{read}"
    data = data.rename(columns=renamed_columns)

    _, ax = plt.subplots(figsize=(8, 4))
    for sample, values in data.items():
        ax.plot(gc_bins, values, linewidth=1, alpha=0.7, label=sample)

    ax.grid(False)
    ax.set_xlim(0, 100)
    ax.set_xlabel("GC content (%)", fontsize=14)
    ax.set_ylabel("Proportion of sequences", fontsize=14)
    ax.set_title(
        "Per-sequence GC content distribution for all samples (R1 and R2)",
        fontsize=16,
    )
    ax.tick_params(axis="both", labelsize=12)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
