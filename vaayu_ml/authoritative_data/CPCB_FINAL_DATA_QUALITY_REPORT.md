# VAAYU D3 – CPCB Final Data Quality Report

**Generated**: 2026-09-25 13:38:34 UTC

## 1. Source
CPCB CAAQMS Data Repository

## 2. Repository URL
https://airquality.cpcb.gov.in/ccr/#/repository/data

## 3. API Acquisition Method
- file-path: `POST /caaqms-common/dataRepository/file-path` (no auth required)
- download: `GET /caaqms-common/dataRepository/download-excel-file?file_name=<path>`
- Station metadata API requires session auth → station IDs curated manually

## 4. Retrieval Period
2023-01-01 – 2024-12-31

## 5. Frequency
Hourly (1H)

## 6. Canonical Cities Attempted
29 / 29

## 7. Stations Discovered
N/A

## 8. Station-Year Files Attempted
0

## 9. Successful Downloads
0

## 10. Failed Downloads
0

## 11. Station-Year Eligibility (≥75% annual coverage)
Passing: 269 / 341 station-years

## 12. City Coverage
Cities with adequate PM2.5 (both years): 19 / 29

| City | 2023 Coverage | 2024 Coverage | Status |
|------|--------------|--------------|--------|
| Agartala | N/A | N/A | ✅ |
| Ahmedabad | N/A | N/A | ✅ |
| Aizawl | N/A | N/A | ⚠️ |
| Bengaluru | N/A | N/A | ✅ |
| Bhopal | N/A | N/A | ✅ |
| Bhubaneswar | N/A | N/A | ⚠️ |
| Chandigarh | N/A | N/A | ✅ |
| Chennai | N/A | N/A | ✅ |
| Dehradun | N/A | N/A | ✅ |
| Delhi | N/A | N/A | ✅ |
| Gangtok | N/A | N/A | ⚠️ |
| Gurugram | N/A | N/A | ✅ |
| Guwahati | N/A | N/A | ✅ |
| Hyderabad | N/A | N/A | ✅ |
| Imphal | N/A | N/A | ⚠️ |
| Itanagar | N/A | N/A | ⚠️ |
| Jaipur | N/A | N/A | ✅ |
| Kohima | N/A | N/A | ⚠️ |
| Kolkata | N/A | N/A | ✅ |
| Lucknow | N/A | N/A | ✅ |
| Mumbai | N/A | N/A | ✅ |
| Panaji | N/A | N/A | ⚠️ |
| Patna | N/A | N/A | ✅ |
| Raipur | N/A | N/A | ✅ |
| Ranchi | N/A | N/A | ⚠️ |
| Shillong | N/A | N/A | ⚠️ |
| Shimla | N/A | N/A | ⚠️ |
| Thiruvananthapuram | N/A | N/A | ✅ |
| Visakhapatnam | N/A | N/A | ✅ |

## 13. Final Station-Hour PM2.5 Rows
2,982,480

## 14. Final City-Hour PM2.5 Rows
349,606

## 15. Final Joined Training Rows
349,486

## 16. PM2.5 Imputation
NONE – only observed CPCB values are used.

## 17. AOD
EXCLUDED from all datasets.

## 18. OpenAQ PM2.5
NOT USED for final authoritative PM2.5.

## 19. Kaggle PM2.5
NOT USED for final authoritative PM2.5.

## 20. Limitations
- Station metadata endpoint requires CPCB session auth; station IDs curated manually.
- Some smaller cities (Agartala, Aizawl, Gangtok, Imphal, Itanagar, Kohima, Shillong) may have fewer/no stations with adequate annual coverage.
- PM2.5 physical range cap: 0 < pm25 ≤ 1000 µg/m³.

## 21. Reproducibility
Run: `python backend/training/data_pipeline/run_cpcb_pipeline.py --all`
Provenance: `vaayu_ml/authoritative_data/cpcb_provenance_manifest.json`
