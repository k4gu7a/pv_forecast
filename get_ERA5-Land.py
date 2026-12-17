import cdsapi

dataset = "reanalysis-era5-land-timeseries"
request = {
    "variable": [
        "2m_dewpoint_temperature",
        "2m_temperature",
        "surface_solar_radiation_downwards",
        "surface_thermal_radiation_downwards"
    ],
    "location": {"longitude": 139.0625, "latitude": 35.8},
    "date": ["2026-03-24/2026-11-30"],
    "data_format": "csv"
}

client = cdsapi.Client()
client.retrieve(dataset, request).download()