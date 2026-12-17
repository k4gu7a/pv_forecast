import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time

from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from astral import LocationInfo
from astral.sun import sun

from keras.models import Sequential
from keras.layers import Input, Dense, GRU, Dropout
from tensorflow.keras.callbacks import EarlyStopping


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

# 発電電力列：数値列が複数ある場合は指定する
PV_POWER_COLUMN = None

# 元のGRUと同じ設定
timesteps = 24        # 30分 × 24 = 過去12時間
neuron = 126
actfunc = "tanh"
dropout = 0.2
epochs = 300
batch_size = 128


# ==================================================
# 2. ERA5-Landの読み込み
# ==================================================

df_temp = pd.read_csv(TEMP_CSV)
df_rad = pd.read_csv(RADIATION_CSV)

df_era5 = pd.merge(
    df_temp[["valid_time", "t2m", "d2m"]],
    df_rad[["valid_time", "ssrd", "strd"]],
    on="valid_time"
)

# UTC → JST
df_era5["datetime"] = (
    pd.to_datetime(df_era5["valid_time"], utc=True)
    .dt.tz_convert("Asia/Tokyo")
)

df_era5 = df_era5.set_index("datetime").sort_index()


# ==================================================
# 3. 気象データの加工
# ==================================================

# K → ℃
df_era5["temp_c"] = df_era5["t2m"] - 273.15
df_era5["dewpoint_c"] = df_era5["d2m"] - 273.15

# 相対湿度
t = df_era5["temp_c"]
td = df_era5["dewpoint_c"]

df_era5["rh"] = 100 * np.exp(
    (17.625 * td / (243.04 + td))
    - (17.625 * t / (243.04 + t))
)

df_era5["rh"] = df_era5["rh"].clip(0, 100)

# 積算放射量 J/m² → 平均放射量 W/m²
df_era5["solar_wm2"] = df_era5["ssrd"] / 3600
df_era5["thermal_wm2"] = df_era5["strd"] / 3600

# 気温・湿度は30分補間
weather = df_era5[
    ["temp_c", "dewpoint_c", "rh"]
].resample("30min").interpolate("time")

# 放射量は1時間区間の開始時刻に合わせる
radiation = df_era5[
    ["solar_wm2", "thermal_wm2"]
].copy()

radiation.index = radiation.index - pd.Timedelta(hours=1)

# 30分間隔に変換
radiation = radiation.resample("30min").ffill()

df_msm = weather.join(radiation, how="inner")


# ==================================================
# 4. 発電量データ読み込み
# ==================================================

df_pv = pd.read_csv(
    PV_CSV,
    encoding="utf-8-sig",
    index_col="datetime",
    parse_dates=["datetime"]
)

if df_pv.index.tz is None:
    df_pv.index = df_pv.index.tz_localize("Asia/Tokyo")
else:
    df_pv.index = df_pv.index.tz_convert("Asia/Tokyo")

if PV_POWER_COLUMN is None:
    numeric_cols = df_pv.select_dtypes(include="number").columns.tolist()

    if len(numeric_cols) != 1:
        raise ValueError(
            f"発電電力の列を指定してください: {numeric_cols}"
        )

    PV_POWER_COLUMN = numeric_cols[0]

# 5分平均電力（W）→30分平均電力（W）
df_pv_30min = (
    df_pv[PV_POWER_COLUMN]
    .resample("30min")
    .mean()
    .rename("actual_w")
)

# 気象データと発電量を結合
df_all = df_pv_30min.to_frame().join(df_msm)

df_all = df_all.dropna().sort_index()


# ==================================================
# 5. 昼夜判定
# ==================================================

location = LocationInfo(
    latitude=35.7999995,
    longitude=139.0625,
    timezone="Asia/Tokyo"
)

sun_times = {
    date: sun(
        location.observer,
        date=date,
        tzinfo=location.timezone
    )
    for date in set(df_all.index.date)
}

df_all["daylight"] = [
    int(
        sun_times[t.date()]["sunrise"] <= t
        < sun_times[t.date()]["sunset"]
    )
    for t in df_all.index
]


# ==================================================
# 6. 説明変数
# ==================================================

hour = df_all.index.hour + df_all.index.minute / 60

df_all["hour_sin"] = np.sin(2 * np.pi * hour / 24)
df_all["hour_cos"] = np.cos(2 * np.pi * hour / 24)

dayofyear = df_all.index.dayofyear
year_days = np.where(df_all.index.is_leap_year, 366, 365)

df_all["dayofyear_sin"] = np.sin(
    2 * np.pi * dayofyear / year_days
)
df_all["dayofyear_cos"] = np.cos(
    2 * np.pi * dayofyear / year_days
)

feature_cols = [
    "temp_c",
    "dewpoint_c",
    "rh",
    "solar_wm2",
    "thermal_wm2",
    "daylight",
    "hour_sin",
    "hour_cos",
    "dayofyear_sin",
    "dayofyear_cos"
]

feature = df_all[feature_cols]
target = df_all["actual_w"]

print("データ件数:", len(df_all))
print("データ期間:", df_all.index.min(), "～", df_all.index.max())
print("説明変数:", feature.columns.tolist())


# ==================================================
# 7. 学習・テスト分割
# ==================================================

# 全体の80%を学習データにする
train_size = round(feature.shape[0] * 0.8)

train_x = feature.iloc[:train_size, :].copy()
test_x = feature.iloc[train_size:, :].copy()

train_y = target.iloc[:train_size]
test_y = target.iloc[train_size:]

# MinMaxScaler
mms_x = MinMaxScaler()
mms_y = MinMaxScaler()

train_x = mms_x.fit_transform(train_x).astype(np.float32)
test_x = mms_x.transform(test_x).astype(np.float32)

train_y = mms_y.fit_transform(
    train_y.to_numpy().reshape(-1, 1)
)

test_y = mms_y.transform(
    test_y.to_numpy().reshape(-1, 1)
)


# ==================================================
# 8. 入力系列の作成
# ==================================================

def make_sequences(x, y, dates, timesteps):

    data_x = []
    data_y = []
    data_dates = []

    for i in range(timesteps, len(x)):

        xset = x[i-timesteps:i, :]

        data_x.append(xset)
        data_y.append(y[i])
        data_dates.append(dates[i])

    return (
        np.array(data_x, dtype=np.float32),
        np.array(data_y, dtype=np.float32),
        pd.DatetimeIndex(data_dates)
    )

# 学習データ
x_train, y_train, train_dates = make_sequences(
    train_x,
    train_y,
    df_all.index[:train_size],
    timesteps
)

# テストデータ
# 学習データ末尾12時間を連結し、境界の欠落を防ぐ
test_input_x = np.concatenate([
    train_x[-timesteps:],
    test_x
])

test_input_y = np.concatenate([
    train_y[-timesteps:],
    test_y
])

test_input_dates = df_all.index[train_size-timesteps:]

x_test, y_test, test_dates = make_sequences(
    test_input_x,
    test_input_y,
    test_input_dates,
    timesteps
)

print("x_train:", x_train.shape)
print("x_test:", x_test.shape)


# ==================================================
# 9. GRUモデル作成
# ==================================================

start = time.perf_counter()

model_GRU_64 = Sequential()

model_GRU_64.add(
    Input(shape=(timesteps, x_train.shape[2]))
)

model_GRU_64.add(
    GRU(
        neuron,
        activation=actfunc,
        return_sequences=False
    )
)

model_GRU_64.add(Dropout(dropout))
model_GRU_64.add(Dense(1, activation="linear"))

model_GRU_64.compile(
    loss="mean_squared_error",
    optimizer="adam"
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=10,
    min_delta=0.0001,
    restore_best_weights=True
)

history_GRU_64 = model_GRU_64.fit(
    x_train,
    y_train,
    batch_size=batch_size,
    epochs=epochs,
    validation_split=0.2,
    callbacks=[early_stopping],
    shuffle=False
)

end = time.perf_counter()

print(f"学習時間: {(end-start)/60:.2f} min")


# ==================================================
# 10. 学習曲線
# ==================================================

plt.figure(figsize=(15, 8))

plt.plot(
    history_GRU_64.history["loss"],
    label="Train Loss"
)

plt.plot(
    history_GRU_64.history["val_loss"],
    label="Valid Loss"
)

plt.title("ERA5 GRU Model Loss")
plt.ylabel("Loss")
plt.xlabel("Epochs")
plt.legend()
plt.grid(alpha=0.3)

plt.savefig(
    OUTPUT_DIR / "gru_loss.png",
    dpi=300
)
plt.show()


# ==================================================
# 11. 予測
# ==================================================

y_test_pred_GRU_64 = model_GRU_64.predict(x_test)

# スケールを元に戻す
y_test_pred_GRU_64 = mms_y.inverse_transform(
    y_test_pred_GRU_64
)

y_t = mms_y.inverse_transform(y_test)

# 夜間の予測値を0にする
daylight_test = df_all.loc[test_dates, "daylight"].to_numpy()

y_test_pred_GRU_64[daylight_test == 0] = 0

# マイナスの予測値も0に補正
y_test_pred_GRU_64 = np.maximum(
    y_test_pred_GRU_64, 0
)


# ==================================================
# 12. 評価指標
# ==================================================

GRU_RMSE_64 = np.sqrt(
    mean_squared_error(y_t, y_test_pred_GRU_64)
)

GRU_MAE_64 = mean_absolute_error(
    y_t, y_test_pred_GRU_64
)

GRU_R2_64 = r2_score(
    y_t, y_test_pred_GRU_64
)

print("=== ERA5 GRU ===")
print("RMSE:", GRU_RMSE_64)
print("MAE:", GRU_MAE_64)
print("R2:", GRU_R2_64)


# ==================================================
# 13. CSV出力
# ==================================================

pred_GRU = pd.Series(
    y_test_pred_GRU_64.flatten(),
    index=test_dates,
    name="pred_GRU"
)

pred_GRU.index.name = "datetime"

pred_GRU.to_csv(
    OUTPUT_DIR / "gru_predictions.csv"
)

# ==================================================
# 14. 時系列グラフ
# ==================================================

plt.figure(figsize=(30, 8))

plt.plot(
    test_dates,
    y_t.flatten(),
    c="b",
    label="Actual"
)

plt.plot(
    test_dates,
    y_test_pred_GRU_64.flatten(),
    c="r",
    label="ERA5 GRU"
)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ==================================================
# 15. 直近2週間のグラフ
# ==================================================

plt.figure(figsize=(30, 8))

plt.plot(
    test_dates[-672:],
    y_t.flatten()[-672:],
    c="b",
    label="Actual"
)

plt.plot(
    test_dates[-672:],
    y_test_pred_GRU_64.flatten()[-672:],
    c="r",
    label="ERA5 GRU"
)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "gru_comparison.png",
    dpi=300
)
plt.show()


# ==================================================
# 16. 散布図
# ==================================================

actual = y_t.flatten()
predicted = y_test_pred_GRU_64.flatten()

plt.figure(figsize=(7, 7))

plt.scatter(
    actual,
    predicted,
    alpha=0.3,
    s=10
)

max_val = max(actual.max(), predicted.max())

plt.plot(
    [0, max_val],
    [0, max_val],
    color="red"
)

plt.xlabel("Actual (W)")
plt.ylabel("Predictions (W)")
plt.title("ERA5 GRU - Actual vs Predictions")
plt.axis("equal")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "gru_scatter.png",
    dpi=300
)
plt.show()