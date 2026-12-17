from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy.stats import chi2

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

def add_confidence_ellipse(ax, x, y, color, confidence=0.95):

    # 欠損値を除外
    data = np.column_stack([x, y])
    data = data[np.isfinite(data).all(axis=1)]

    if len(data) < 3:
        return

    # 共分散行列
    cov = np.cov(data, rowvar=False)

    # 固有値・固有ベクトル
    eigenvalues, eigenvectors = np.linalg.eigh(cov)

    order = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    # 楕円の回転角
    angle = np.degrees(
        np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0])
    )

    # 95%データ楕円の倍率
    scale = np.sqrt(chi2.ppf(confidence, df=2))

    width, height = 2 * scale * np.sqrt(
        np.maximum(eigenvalues, 0)
    )

    center = data.mean(axis=0)

    ellipse = Ellipse(
        xy=center,
        width=width,
        height=height,
        angle=angle,
        edgecolor=color,
        facecolor=color,
        alpha=0.15,
        linewidth=2
    )

    ax.add_patch(ellipse)

# ==================================================
# 1. 設定
# ==================================================

MSM_LGBM_CSV = Path("results_lgbm_pseudo/predictions.csv")
MSM_GRU_CSV = Path("plots/gen_pred.csv")

ERA5_LGBM_CSV = Path("results_era5/predictions.csv")
ERA5_GRU_CSV = Path("results_era5/gru_predictions.csv")

OUTPUT_DIR = Path("plots/comparison")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 以前のMSM-GRUだけ暫定的に1/2補正
MSM_GRU_DIVISOR = 2

# グラフの表示期間：直近2週間
PLOT_DAYS = 7


# ==================================================
# 2. CSV読み込み
# ==================================================

msm_lgbm = pd.read_csv(
    MSM_LGBM_CSV,
    usecols=["target_time", "actual_w", "pred_lgbm_w"]
)

msm_gru = pd.read_csv(
    MSM_GRU_CSV,
    usecols=["datetime", "pred_GRU"]
)

era5_lgbm = pd.read_csv(
    ERA5_LGBM_CSV,
    usecols=["target_time", "actual_w", "pred_lgbm_w"]
)

era5_gru = pd.read_csv(
    ERA5_GRU_CSV,
    usecols=["datetime", "pred_GRU"]
)


# ==================================================
# 3. 日時をJSTに統一
# ==================================================

def to_jst(series):
    return (
        pd.to_datetime(series, utc=True)
        .dt.tz_convert("Asia/Tokyo")
    )


msm_lgbm["dt"] = to_jst(msm_lgbm["target_time"])
msm_gru["dt"] = to_jst(msm_gru["datetime"])

era5_lgbm["dt"] = to_jst(era5_lgbm["target_time"])
era5_gru["dt"] = to_jst(era5_gru["datetime"])


# ==================================================
# 4. 列名変更
# ==================================================

msm_lgbm = msm_lgbm.rename(columns={
    "actual_w": "actual_msm_w",
    "pred_lgbm_w": "pred_msm_lgbm_w"
})

msm_gru = msm_gru.rename(columns={
    "pred_GRU": "pred_msm_gru_w"
})

era5_lgbm = era5_lgbm.rename(columns={
    "actual_w": "actual_era5_lgbm_w",
    "pred_lgbm_w": "pred_era5_lgbm_w"
})

era5_gru = era5_gru.rename(columns={
    "pred_GRU": "pred_era5_gru_w"
})


# ==================================================
# 5. 日時で結合
# ==================================================

df = pd.merge(
    msm_lgbm[["dt", "actual_msm_w", "pred_msm_lgbm_w"]],
    msm_gru[["dt", "pred_msm_gru_w"]],
    on="dt",
    how="inner",
    validate="one_to_one"
)

df = pd.merge(
    df,
    era5_lgbm[
        ["dt", "actual_era5_lgbm_w", "pred_era5_lgbm_w"]
    ],
    on="dt",
    how="inner",
    validate="one_to_one"
)

df = pd.merge(
    df,
    era5_gru[["dt", "pred_era5_gru_w"]],
    on="dt",
    how="inner",
    validate="one_to_one"
)

df = df.sort_values("dt").reset_index(drop=True)

if df.empty:
    raise ValueError(
        "結合結果が空です。各CSVの予測期間を確認してください。"
    )

# 実測値はMSM-LightGBM側を使用
df["actual_w"] = df["actual_msm_w"]

# MSM-GRUの暫定補正
df["pred_msm_gru_w"] /= MSM_GRU_DIVISOR

# 実測値の整合性確認
actual_diff = (
    df["actual_msm_w"] - df["actual_era5_lgbm_w"]
).abs()

print("実測値の最大差:", actual_diff.max())

if actual_diff.max() > 1e-6:
    print("警告：MSM版とERA5版で実測値が一致していません。")


# ==================================================
# 6. 保存
# ==================================================

df.to_csv(
    OUTPUT_DIR / "merged_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

print("結合件数:", len(df))
print("比較開始:", df["dt"].min())
print("比較終了:", df["dt"].max())


# ==================================================
# 7. 精度評価
# ==================================================

models = {
    "MSM-LightGBM": "pred_msm_lgbm_w",
    "MSM-GRU": "pred_msm_gru_w",
    "ERA5-LightGBM": "pred_era5_lgbm_w",
    "ERA5-GRU": "pred_era5_gru_w"
}

metrics = []

for name, col in models.items():

    actual = df["actual_w"]
    predicted = df[col]

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    metrics.append({
        "Model": name,
        "MAE_W": mae,
        "RMSE_W": rmse,
        "R2": r2
    })

metrics_df = pd.DataFrame(metrics)

print("\n=== 4モデル精度比較 ===")
print(metrics_df.to_string(index=False))

metrics_df.to_csv(
    OUTPUT_DIR / "metrics_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# 8. 時系列グラフ
# ==================================================

end_date = df["dt"].max()
start_date = end_date - pd.Timedelta(days=PLOT_DAYS)

plot_df = df[df["dt"] >= start_date]

plt.figure(figsize=(18, 7))

plt.plot(
    plot_df["dt"],
    plot_df["actual_w"],
    label="Actual",
    color="black",
    linewidth=1.8
)

plt.plot(
    plot_df["dt"],
    plot_df["pred_msm_lgbm_w"],
    label="MSM-LightGBM",
    alpha=0.75
)

plt.plot(
    plot_df["dt"],
    plot_df["pred_msm_gru_w"],
    label="MSM-GRU",
    alpha=0.75
)

plt.plot(
    plot_df["dt"],
    plot_df["pred_era5_lgbm_w"],
    label="ERA5-LightGBM",
    alpha=0.75
)

plt.plot(
    plot_df["dt"],
    plot_df["pred_era5_gru_w"],
    label="ERA5-GRU",
    alpha=0.75
)

plt.xlabel("Datetime")
plt.ylabel("Power (W)")
plt.title("Actual vs Four Prediction Models")
plt.legend()
plt.grid(alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "comparison_4models.png",
    dpi=300
)
plt.show()


# ==================================================
# 9. 散布図（4モデルを重ねる）
# ==================================================

colors = {
    "MSM-LightGBM": "green",
    "MSM-GRU": "blue",
    "ERA5-LightGBM": "orange",
    "ERA5-GRU": "purple"
}

plt.figure(figsize=(12, 6))

for name, col in models.items():

    error = df[col] - df["actual_w"]

    plt.scatter(
        df["actual_w"],
        error,
        s=20,
        alpha=0.2,
        color=colors[name],
        label=name
    )

plt.axhline(0, color="red", linestyle="--")

plt.xlabel("Actual Power (W)")
plt.ylabel("Prediction Error (W)")
plt.title("Prediction Residuals")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "residual_comparison.png",
    dpi=300
)
plt.show()

# ==================================================
# 10. モデル別散布図（2×2）
# ==================================================

fig, axes = plt.subplots(2, 2, figsize=(12, 12))

max_val = df[
    ["actual_w"] + list(models.values())
].max().max()

for ax, (name, col) in zip(axes.flatten(), models.items()):

    ax.scatter(
        df["actual_w"],
        df[col],
        s=12,
        alpha=0.3,
        color=colors[name]
    )

    ax.plot(
        [0, max_val],
        [0, max_val],
        color="red",
        linestyle="--"
    )

    ax.set_title(name)
    ax.set_xlabel("Actual (W)")
    ax.set_ylabel("Predicted (W)")
    ax.set_xlim(0, max_val)
    ax.set_ylim(0, max_val)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "scatter_4models_separate.png",
    dpi=300
)
plt.show()