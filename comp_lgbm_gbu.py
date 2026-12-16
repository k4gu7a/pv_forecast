from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

LGBM_CSV = Path("results_lgbm_pseudo/predictions.csv")
GRU_CSV = Path("plots/gen_pred.csv")

OUTPUT_DIR = Path("plots")
OUTPUT_DIR.mkdir(exist_ok=True)

MERGED_CSV_DIR = Path("results_lgbm_pseudo")
MERGED_CSV_DIR.mkdir(exist_ok=True)

lgbm = pd.read_csv(LGBM_CSV, usecols=["target_time", "actual_w", "pred_lgbm_w"], encoding="utf-8")
gru = pd.read_csv(GRU_CSV, encoding="utf-8")

lgbm["target_time"] = pd.to_datetime(lgbm["target_time"])
gru["datetime"] = pd.to_datetime(gru["datetime"])

df = pd.merge(
    lgbm,
    gru,
    left_on="target_time",
    right_on="datetime",
    how="inner"
)

df = df.sort_values("target_time")

df["pred_GRU"] = df["pred_GRU"] / 2

print(df.head())
print(df.columns)

df.to_csv(MERGED_CSV_DIR / "merged_predictions.csv")

plt.figure(figsize=(16, 6))

plt.plot(df["target_time"][-336:], df["actual_w"][-336:],
         label="Actual", color="black", linewidth=1.5)

plt.plot(df["target_time"][-336:], df["pred_lgbm_w"][-336:],
         label="LightGBM", alpha=0.8)

plt.plot(df["target_time"][-336:], df["pred_GRU"][-336:],
         label="GRU", alpha=0.8)

plt.xlabel("Datetime")
plt.ylabel("Power (W)")
plt.title("Actual vs LightGBM vs GRU")
plt.legend()
plt.grid(alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "comparison.png", dpi=300)
plt.show()

plt.scatter(df["pred_GRU"], df["actual_w"], color="blue", alpha=0.3, label="GRU")
plt.scatter(df["pred_lgbm_w"], df["actual_w"], color="green", alpha=0.3, label="LGBM")
plt.xlabel('actual')
plt.ylabel('predictions')
plt.title('Actual vs GRU vs LGBM')
plt.plot([min(df["actual_w"]), max(df["actual_w"])], [min(df["actual_w"]), max(df["actual_w"])], color='red')  # 45度線
plt.savefig(OUTPUT_DIR / "comp_lgbm_gru.png", dpi=300)
plt.legend()
plt.show()