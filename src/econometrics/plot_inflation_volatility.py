import pandas as pd
import matplotlib.pyplot as plt
from src.utils.paths import PROCESSED_DATA_DIR, REPORTS_DIR

df = pd.read_csv(
    PROCESSED_DATA_DIR / "up_food_cpi_with_volatility.csv"
)

df["date"] = pd.to_datetime(df["date"])

# Chart 1: Rural vs Urban volatility by subgroup
summary = (
    df.groupby(["sector", "subgroup"])["inflation"]
    .std()
    .unstack("sector")
)

ax = summary.plot(
    kind="bar",
    figsize=(13, 6),
    width=0.8
)

ax.set_title("Rural vs Urban Food Inflation Volatility")
ax.set_xlabel("Food Subgroup")
ax.set_ylabel("Standard Deviation (Percentage Points)")
ax.legend(title="Sector")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    REPORTS_DIR / "rural_urban_volatility.png",
    dpi=300
)
plt.close()

# Chart 2: Overall rolling volatility
overall = df[
    df["subgroup"] == "Food and Beverages-Overall"
]

fig, ax = plt.subplots(figsize=(12, 5))

for sector in ["Rural", "Urban"]:
    temp = overall[overall["sector"] == sector]

    ax.plot(
        temp["date"],
        temp["rolling_12m_volatility"],
        label=sector
    )

ax.set_title("Rolling 12-Month Food Inflation Volatility")
ax.set_xlabel("Year")
ax.set_ylabel("Standard Deviation (Percentage Points)")
ax.legend(title="Sector")
ax.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    REPORTS_DIR / "overall_rolling_volatility.png",
    dpi=300
)
plt.close()

print("Both volatility charts generated successfully.")
print("Saved in:", REPORTS_DIR)