
import pandas as pd
import matplotlib.pyplot as plt

from src.utils.paths import REPORTS_DIR


def main():

    df = pd.read_csv(
        REPORTS_DIR / "pre_post_shift_test.csv"
    )

    plot_data = df.set_index("Sector")[
        ["Pre_Mean", "Post_Mean"]
    ]

    plot_data.columns = ["Pre-COVID", "Post-COVID"]

    ax = plot_data.plot(
        kind="bar",
        figsize=(9, 5),
        width=0.7
    )

    ax.set_title("Pre-COVID vs Post-COVID Food Inflation")
    ax.set_ylabel("Mean Inflation (%)")
    ax.set_xlabel("Sector")
    ax.set_xticklabels(["Rural", "Urban"], rotation=0)
    ax.legend(title="Period")

    plt.tight_layout()

    output = REPORTS_DIR / "pre_post_inflation_comparison.png"

    plt.savefig(output, dpi=300)
    plt.close()

    print("Chart saved:", output)


if __name__ == "__main__":
    main()
