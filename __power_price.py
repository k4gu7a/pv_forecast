from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import japanize_matplotlib

# =========================
# 設定
# =========================

JEPX_CSV = Path("data/power__price/spot_summary_2026.csv")
LGBM_CSV = Path("results_lgbm_pseudo/predictions.csv")

OUTPUT_DIR = Path("plots")
OUTPUT_DIR.mkdir(exist_ok=True)

DELAY_HOURS = 6
SLOTS_PER_HOUR = 2
DELAY_SLOTS = DELAY_HOURS * SLOTS_PER_HOUR   # 12

# =========================
# 1. JEPXデータ読み込み
# =========================

jepx = pd.read_csv(JEPX_CSV, encoding="cp932")

jepx = jepx[
    ["受渡日", "時刻コード", "エリアプライス東京(円/kWh)"]
].copy()

jepx = jepx.rename(columns={
    "エリアプライス東京(円/kWh)": "price"
})

# 時刻コード（1～48）を日時に変換
jepx["dt"] = (
    pd.to_datetime(jepx["受渡日"])
    + pd.to_timedelta(
        (jepx["時刻コード"] - 1) * 30,
        unit="m"
    )
)

jepx["price"] = pd.to_numeric(jepx["price"], errors="coerce")
jepx = jepx[["dt", "price"]].sort_values("dt")

# =========================
# 2. LightGBM予測データ読み込み
# =========================

lgbm = pd.read_csv(
    LGBM_CSV,
    usecols=["target_time", "actual_w", "pred_lgbm_w"]
)

lgbm["dt"] = pd.to_datetime(
    lgbm["target_time"],
    utc=True
).dt.tz_convert("Asia/Tokyo").dt.tz_localize(None)

# =========================
# 3. 日時で結合
# =========================

df = pd.merge(
    lgbm,
    jepx,
    on="dt",
    how="inner",
    validate="one_to_one"
).sort_values("dt")

if df.empty:
    raise ValueError("日時が一致しません。タイムゾーンや時刻の定義を確認してください。")

print(df.head())
print(f"結合件数: {len(df)}")

# =========================
# 4. 発電量をkWhに変換
# =========================
# pred_lgbm_w, actual_w は「30分平均電力(W)」前提
# 30分積算電力量(kWh) = W * 0.5h / 1000 = W / 2000
df["pred_kwh"] = df["pred_lgbm_w"].clip(lower=0) / 2000
df["actual_kwh"] = df["actual_w"].clip(lower=0) / 2000

# =========================
# 5. 6時間後の価格を作成
# =========================
# t の発電を t+6h の価格で売る
df["price_delay_6h"] = df["price"].shift(-DELAY_SLOTS)

# 6時間後価格がない末尾は比較できないので除外
df_plot = df.dropna(subset=["price_delay_6h"]).copy()

# =========================
# 6. 収益計算
# =========================
# 予測発電量ベース
df_plot["revenue_now_pred"] = df_plot["pred_kwh"] * df_plot["price"]
df_plot["revenue_delay6h_pred"] = df_plot["pred_kwh"] * df_plot["price_delay_6h"]

# 実測発電量ベース（参考）
df_plot["revenue_now_actual"] = df_plot["actual_kwh"] * df_plot["price"]
df_plot["revenue_delay6h_actual"] = df_plot["actual_kwh"] * df_plot["price_delay_6h"]

# 差分
df_plot["diff_pred"] = df_plot["revenue_delay6h_pred"] - df_plot["revenue_now_pred"]
df_plot["diff_actual"] = df_plot["revenue_delay6h_actual"] - df_plot["revenue_now_actual"]

# 保存
df_plot.to_csv(OUTPUT_DIR / "revenue_delay6h_comparison.csv", index=False, encoding="utf-8-sig")

# =========================
# 7. 時系列グラフ（予測発電量ベース）
# =========================
plt.figure(figsize=(16, 6))

plt.plot(df_plot["dt"], df_plot["revenue_now_pred"], label="Sell now (predicted generation)")
plt.plot(df_plot["dt"], df_plot["revenue_delay6h_pred"], label="Sell 6 hours later (predicted generation)")

plt.xlabel("dt")
plt.ylabel("収益 /30min")
plt.title("収益比較：即売り vs 6時間後")
plt.legend()
plt.ylim(None, 30)
plt.grid(alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "revenue_now_vs_delay6h_pred.png", dpi=300)
plt.show()

# =========================
# 8. 時系列グラフ（実測発電量ベース）
# =========================
plt.figure(figsize=(16, 6))

plt.plot(df_plot["dt"], df_plot["revenue_now_actual"], label="Sell now (actual generation)")
plt.plot(df_plot["dt"], df_plot["revenue_delay6h_actual"], label="Sell 6 hours later (actual generation)")

plt.xlabel("dt")
plt.ylabel("収益 /30min")
plt.title("収益比較（実測値）：即売り vs 6時間後")
plt.legend()
plt.ylim(None, 30)
plt.grid(alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "revenue_now_vs_delay6h_actual.png", dpi=300)
plt.show()

# =========================
# 9. 差分グラフ
# =========================
plt.figure(figsize=(16, 5))

plt.plot(df_plot["dt"], df_plot["diff_pred"], label="Delay6h - Now (predicted generation)")

plt.axhline(0, color="black", linewidth=1)
plt.xlabel("dt")
plt.ylabel("収益差分 /30min")
plt.title("収益差分：即売り vs 6時間後")
plt.legend()
plt.grid(alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "revenue_diff_delay6h_pred.png", dpi=300)
plt.show()

# =========================
# 10. 合計収益を表示
# =========================
summary = pd.DataFrame({
    "case": [
        "sell_now_pred",
        "sell_6h_later_pred",
        "sell_now_actual",
        "sell_6h_later_actual"
    ],
    "total_revenue_jpy": [
        df_plot["revenue_now_pred"].sum(),
        df_plot["revenue_delay6h_pred"].sum(),
        df_plot["revenue_now_actual"].sum(),
        df_plot["revenue_delay6h_actual"].sum()
    ]
})

print(summary)