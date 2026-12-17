from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==================================================
# 1. 設定
# ==================================================

TEMP_CSV = Path(
    "data/era5/reanalysis-era5-land-timeseries-sfc-2m-temperaturefst8ugzd.csv"
)

RADIATION_CSV = Path(
    "data/era5/reanalysis-era5-land-timeseries-sfc-radiation-heatim8ay49g.csv"
)

PV_CSV = Path(
    "data/power_generation/pvoutput/112207/processed/"
    "112207_pro_20260324-20261130.csv"
)

OUTPUT_DIR = Path("results_era5")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# PVの5分平均電力(W)が入っている列名
# Noneの場合は数値列が1つだけなら自動選択
PV_POWER_COLUMN = None

# ==================================================
# 2. ERA5-Landの読み込み
# ==================================================

temp = pd.read_csv(TEMP_CSV)
radiation = pd.read_csv(RADIATION_CSV)

era5 = pd.merge(
    temp[["valid_time", "t2m", "d2m"]],
    radiation[["valid_time", "ssrd", "strd"]],
    on="valid_time",
    validate="one_to_one"
)

# ERA5の日時はUTC
era5["dt"] = (
    pd.to_datetime(era5["valid_time"], utc=True)
    .dt.tz_convert("Asia/Tokyo")
)

era5 = era5.set_index("dt").sort_index()

# ==================================================
# 3. 特徴量作成
# ==================================================

# 気温・露点温度を摂氏に変換
era5["temp_c"] = era5["t2m"] - 273.15
era5["dewpoint_c"] = era5["d2m"] - 273.15

# 相対湿度を気温と露点から計算（近似式）
t = era5["temp_c"]
td = era5["dewpoint_c"]

era5["rh"] = 100 * np.exp(
    (17.625 * td / (243.04 + td))
    - (17.625 * t / (243.04 + t))
)
era5["rh"] = era5["rh"].clip(0, 100)

# 1時間積算放射量(J/m²) → 時間平均(W/m²)
era5["solar_wm2"] = era5["ssrd"] / 3600
era5["thermal_wm2"] = era5["strd"] / 3600

# 積算放射量の時刻を対象区間の開始時刻に変更
rad = era5[["solar_wm2", "thermal_wm2"]].copy()
rad.index = rad.index - pd.Timedelta(hours=1)

# 気温・露点・湿度は瞬時値として30分補間
weather = era5[["temp_c", "dewpoint_c", "rh"]]
weather = weather.resample("30min").interpolate("time")

# 放射量は各1時間区間内で一定として30分化
rad = rad.resample("30min").ffill()

features = weather.join(rad, how="inner")

# 日時の周期特徴量
hour = features.index.hour + features.index.minute / 60

features["hour_sin"] = np.sin(2 * np.pi * hour / 24)
features["hour_cos"] = np.cos(2 * np.pi * hour / 24)

dayofyear = features.index.dayofyear
year_days = np.where(features.index.is_leap_year, 366, 365)

features["dayofyear_sin"] = np.sin(
    2 * np.pi * dayofyear / year_days
)
features["dayofyear_cos"] = np.cos(
    2 * np.pi * dayofyear / year_days
)

# ==================================================
# 4. 実測発電量の読み込み
# ==================================================

pv = pd.read_csv(
    PV_CSV,
    encoding="utf-8-sig",
    index_col="datetime",
    parse_dates=["datetime"]
)

pv.index = pd.to_datetime(pv.index)

if pv.index.tz is None:
    pv.index = pv.index.tz_localize("Asia/Tokyo")
else:
    pv.index = pv.index.tz_convert("Asia/Tokyo")

if PV_POWER_COLUMN is None:
    numeric_cols = pv.select_dtypes(include="number").columns.tolist()

    if len(numeric_cols) != 1:
        raise ValueError(
            f"発電電力の列を指定してください。候補: {numeric_cols}"
        )

    PV_POWER_COLUMN = numeric_cols[0]

# 元データは5分平均電力(W)という前提
# 30分平均電力(W)へ変換
pv_30min = (
    pv[PV_POWER_COLUMN]
    .resample("30min")
    .mean()
    .rename("actual_w")
)

# ==================================================
# 5. データ結合
# ==================================================

df = features.join(pv_30min, how="inner")
df = df.dropna().sort_index()

feature_cols = [
    "temp_c",
    "dewpoint_c",
    "rh",
    "solar_wm2",
    "thermal_wm2",
    "hour_sin",
    "hour_cos",
    "dayofyear_sin",
    "dayofyear_cos"
]

X = df[feature_cols]
y = df["actual_w"]

print("データ件数:", len(df))
print("開始日時:", df.index.min())
print("終了日時:", df.index.max())

# ==================================================
# 6. 学習・テストデータ分割
# ==================================================

train_size = int(len(df) * 0.8)

X_train = X.iloc[:train_size]
X_test = X.iloc[train_size:]

y_train = y.iloc[:train_size]
y_test = y.iloc[train_size:]

# ==================================================
# 7. LightGBMモデル
# ==================================================

model = lgb.LGBMRegressor(
    n_estimators=500,
    learning_rate=0.03,
    num_leaves=31,
    random_state=42,
    verbosity=-1
)

model.fit(
    X_train,
    y_train,
    eval_set=[(X_test, y_test)],
    callbacks=[
        lgb.early_stopping(30, verbose=False)
    ]
)

# ==================================================
# 8. 予測・評価
# ==================================================

pred = model.predict(X_test)
pred = np.clip(pred, 0, None)

mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))
r2 = r2_score(y_test, pred)

print(f"MAE:  {mae:.3f} W")
print(f"RMSE: {rmse:.3f} W")
print(f"R²:   {r2:.4f}")

# ==================================================
# 9. CSV出力
# ==================================================

result = pd.DataFrame({
    "target_time": X_test.index,
    "actual_w": y_test.to_numpy(),
    "pred_lgbm_w": pred
})

result.to_csv(
    OUTPUT_DIR / "predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

print("CSV出力完了")

# ==================================================
# 10. 時系列グラフ
# ==================================================

plt.figure(figsize=(16, 6))

plt.plot(
    result["target_time"],
    result["actual_w"],
    label="Actual",
    color="black",
    alpha=0.7
)

plt.plot(
    result["target_time"],
    result["pred_lgbm_w"],
    label="ERA5-LightGBM",
    alpha=0.8
)

plt.xlabel("Datetime")
plt.ylabel("Power (W)")
plt.title("ERA5-Land LightGBM Prediction")
plt.legend()
plt.grid(alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "prediction.png",
    dpi=300
)

plt.show()