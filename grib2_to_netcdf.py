import subprocess
import time
import os
from pathlib import Path
from datetime import datetime, timedelta

start = time.perf_counter()

# =========================
# 設定
# =========================

START_DATE = "2026-03-24"
END_DATE   = "2026-11-30"

base_path = Path(os.getcwd()) / "data" / "msm-s_auto"
output_folder = base_path / "nc"

output_folder.mkdir(parents=True, exist_ok=True)

variables = ":(UGRD|VGRD|TMP|RH|LCDC|MCDC|HCDC|TCDC|APCP|DSWRF):"

# =========================
# ファイル名生成
# =========================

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

    grib2_folder = base_path / year / month

    for k, f_name in enumerate(target_files, start=1):

        grib2_path = grib2_folder / f_name
        nc_path = output_folder / f"{year}{month}{day}_{k}.nc"

        temp_grib = nc_path.with_suffix(".small.grib2")

        # 元ファイルが存在しない場合はスキップ
        if not grib2_path.exists():
            print(f"Missing: {grib2_path}")
            continue

        # 変換済みファイルはスキップ
        if nc_path.exists() and nc_path.stat().st_size > 0:
            print(f"Skip: {nc_path}")
            continue

        print(f"Converting: {grib2_path.name}")

        try:
            # 必要な変数・範囲だけ抽出
            subprocess.run(
                [
                    "wgrib2",
                    str(grib2_path),
                    "-match",
                    variables,
                    "-small_grib",
                    "139.0000:139.1250",
                    "35.7500:35.8500",
                    str(temp_grib),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )

            # GRIB2 → NetCDF
            subprocess.run(
                [
                    "wgrib2",
                    str(temp_grib),
                    "-netcdf",
                    str(nc_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )

            print(f"Success: {nc_path.name}")

        except subprocess.CalledProcessError as error:
            nc_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Convert failed: {grib2_path}"
            ) from error

        finally:
            temp_grib.unlink(missing_ok=True)

    current_date += timedelta(days=1)


# =========================
# 処理時間
# =========================

end = time.perf_counter()
print(f"Elapsed time: {(end - start) / 60:.2f} min")