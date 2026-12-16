from pathlib import Path
import pandas as pd

LGBM_CSV = Path("results_lgbm_pseudo/predictions.csv")
GRU_CSV = Path("plots/gen_pred.csv")

MERGED_CSV_DIR = Path("results_lgbm_pseudo")
MERGED_CSV_DIR.mkdir(exist_ok=True)

lgbm = pd.read_csv(LGBM_CSV, encoding="utf-8")
gru = pd.read_csv(GRU_CSV, encoding="utf-8")

lgbm["target_time"] = pd.to_datetime(lgbm["target_time"])
gru["datetime"] = pd.to_datetime(gru["datetime"])

# print("=== LightGBM ===")
# print(lgbm["target_time"].dtype)
# print(lgbm["target_time"].min())
# print(lgbm["target_time"].max())
# print(lgbm["target_time"].head(10))

# print("\n=== GRU ===")
# print(gru["datetime"].dtype)
# print(gru["datetime"].min())
# print(gru["datetime"].max())
# print(gru["datetime"].head(10))

# print("\n=== 重複する日時の数 ===")
# print(
#     len(
#         set(lgbm["target_time"])
#         & set(gru["datetime"])
#     )
# )

df = pd.merge(
    lgbm,
    gru,
    left_on="target_time",
    right_on="datetime",
    how="inner"
)

df = pd.merge(
    lgbm,
    gru,
    left_on="target_time",
    right_on="datetime",
    how="inner"
)

df = df.sort_values("target_time")

df["pred_GRU"] = df["pred_GRU"] / 2

# print(df.head())
# print(df.columns)

df.to_csv(MERGED_CSV_DIR / "merged_predictions.csv")