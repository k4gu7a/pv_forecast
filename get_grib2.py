import urllib.request
import urllib.error
import os
import time
from datetime import datetime, timedelta

start = time.perf_counter()

# =========================
# 設定
# =========================

START_DATE = "2026-03-24"
END_DATE   = "2026-11-30"

base_url = "http://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original"
base_path = os.path.join(os.getcwd(), "data", "msm-s_auto")

# =========================
# ダウンロード関数
# =========================

def download_file(url, dst_path):
    # 既に存在するファイルはスキップ
    if os.path.exists(dst_path) and os.path.getsize(dst_path) > 0:
        print(f"Skip: {dst_path}")
        return

    try:
        with urllib.request.urlopen(url, timeout=60) as web_file:
            with open(dst_path, "wb") as local_file:
                local_file.write(web_file.read())

        print(f"Success: {dst_path}")

    except urllib.error.HTTPError as e:
        print(f"Failed: {url}")
        print(f"HTTP error: {e.code}")

    except urllib.error.URLError as e:
        print(f"Connection error: {url}")
        print(e.reason)


def generate_filename(year, month, day):
    filerange = ("FH16-33", "FH34-39", "FH40-51")

    filenames = []
    for h_range in filerange:
        filenames.append(
            f"Z__C_RJTD_{year}{month}{day}120000_MSM_GPV_Rjp_Lsurf_{h_range}_grib2.bin"
        )

    return filenames


# =========================
# 日付範囲の処理
# =========================

start_date = datetime.strptime(START_DATE, "%Y-%m-%d")
end_date = datetime.strptime(END_DATE, "%Y-%m-%d")

if start_date > end_date:
    raise ValueError("START_DATE は END_DATE 以前にしてください。")

current_date = start_date

while current_date <= end_date:

    year = current_date.strftime("%Y")
    month = current_date.strftime("%m")
    day = current_date.strftime("%d")

    target_files = generate_filename(year, month, day)

    target_folder = os.path.join(base_path, year, month)
    os.makedirs(target_folder, exist_ok=True)

    for f_name in target_files:

        target_url = f"{base_url}/{year}/{month}/{day}/{f_name}"
        target_path = os.path.join(target_folder, f_name)

        download_file(target_url, target_path)

    current_date += timedelta(days=1)


# =========================
# 処理時間
# =========================

end = time.perf_counter()
print(f"Elapsed time: {(end - start) / 60:.2f} min")