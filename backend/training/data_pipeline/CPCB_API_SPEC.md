# CPCB CAAQMS Data Repository – API Specification

**Source**: https://airquality.cpcb.gov.in/ccr/#/repository/data  
**Reverse-engineered from**: CPCB frontend JavaScript bundle (chunk-WS3F7DZQ.js, chunk-M6RJ4KKI.js)  
**Verified**: 2026-09-23

---

## Base URL

```
https://airquality.cpcb.gov.in/caaqms-common/dataRepository
```

---

## 1. `file-path` – List available file years for a station

### Endpoint
```
POST https://airquality.cpcb.gov.in/caaqms-common/dataRepository/file-path
```

### Headers
```
Content-Type: application/json
Accept: application/json, text/plain, */*
Origin: https://airquality.cpcb.gov.in
Referer: https://airquality.cpcb.gov.in/ccr/
```

### Request Body (JSON)
```json
{
  "station_id": "site_293",
  "station_name": "Alandur Bus Depot, Chennai - CPCB",
  "state": "",
  "city": "",
  "frequency": "1H",
  "dataType": "raw"
}
```

**Field notes**:
- `station_id`: CPCB station identifier in format `site_<number>` (NOT the raw integer)
- `station_name`: Full station name string (can be empty or partial; station_id drives resolution)
- `state`: Can be empty string — station_id is sufficient
- `city`: Can be empty string
- `frequency`: Frequency code — `1H` for hourly, `1D` for daily
- `dataType`: Always `"raw"` for CSV data repository files

### Example Response (200 OK)
```json
{
  "data": [
    {"filepath": "/Raw_data/1Hr/2026/site_293_Alandur_Bus_Depot_Chennai_CPCB_1Hr.csv", "year": "2026"},
    {"filepath": "/Raw_data/1Hr/2025/site_293_Alandur_Bus_Depot_Chennai_CPCB_1Hr.csv", "year": "2025"},
    {"filepath": "/Raw_data/1Hr/2024/site_293_Alandur_Bus_Depot_Chennai_CPCB_1Hr.csv", "year": "2024"},
    {"filepath": "/Raw_data/1Hr/2023/site_293_Alandur_Bus_Depot_Chennai_CPCB_1Hr.csv", "year": "2023"},
    {"filepath": "/Raw_data/1Hr/2022/site_293_Alandur_Bus_Depot_Chennai_CPCB_1Hr.csv", "year": "2022"}
  ]
}
```

**Response notes**:
- Returns list of all available year files for the station/frequency combination
- If `data` is empty list: station has no data (or wrong station_id format)
- `filepath` is a relative path that must be passed to the download endpoint

### Failure Response (no data)
```json
{"data": [], "status": "success"}
```

---

## 2. `download-excel-file` – Download a specific year CSV file

### Endpoint
```
GET https://airquality.cpcb.gov.in/caaqms-common/dataRepository/download-excel-file?file_name=<filepath>
```

### Headers
```
Accept: */*
Referer: https://airquality.cpcb.gov.in/ccr/
```

### Query Parameters
| Parameter | Description | Example |
|-----------|-------------|---------|
| `file_name` | Filepath from `file-path` response | `/Raw_data/1Hr/2023/site_293_Alandur_Bus_Depot_Chennai_CPCB_1Hr.csv` |

### Example Request
```
GET https://airquality.cpcb.gov.in/caaqms-common/dataRepository/download-excel-file?file_name=/Raw_data/1Hr/2023/site_293_Alandur_Bus_Depot_Chennai_CPCB_1Hr.csv
```

### Response
- **200 OK**: Raw CSV file content (text/csv or application/octet-stream)
- **400 Bad Request**: Missing or invalid `file_name` parameter
- **404 Not Found**: File does not exist on server

### Verified successful download
- site_293 / 2023 / 1Hr: ✅ HTTP 200, 1,659,039 bytes
- CSV columns: `Timestamp,PM2.5 (µg/m³),PM10 (µg/m³),NO (µg/m³),NO2 (µg/m³),...`

---

## 3. Station Metadata APIs (require authentication)

The following endpoints exist in the CPCB frontend but require session authentication:

### `get-site-station-master-data-list`
```
POST https://airquality.cpcb.gov.in/projectworkflow/client/custom/query/get-site-station-master-data-list
```
Returns 401 Unauthorized without session token.

### `get-state-master-list-data`
```
POST https://airquality.cpcb.gov.in/projectworkflow/client/custom/query/get-state-master-list-data  
```

### `get-city-master-list`
```
POST https://airquality.cpcb.gov.in/projectworkflow/client/custom/query/get-city-master-list
```
With body: `"state_code IS '<STATE_CODE>'"`

---

## CPCB CSV File Schema

### Header Row
```
Timestamp,PM2.5 (µg/m³),PM10 (µg/m³),NO (µg/m³),NO2 (µg/m³),NOx (ppb),NH3 (µg/m³),SO2 (µg/m³),CO (mg/m³),Ozone (µg/m³),Benzene (µg/m³),Toluene (µg/m³),Xylene (µg/m³),O Xylene (µg/m³),Eth-Benzene (µg/m³),MP-Xylene (µg/m³),AT (°C),RH (%),WS (m/s),WD (deg),RF (mm),TOT-RF (mm),SR (W/mt2),BP (mmHg),VWS (m/s)
```

### Target Column
```
PM2.5 (µg/m³)
```

### Timestamp Format
```
YYYY-MM-DD HH:MM:SS
```
- Timezone: **Asia/Kolkata (IST, UTC+5:30)**
- Must be converted to UTC for joining with meteorology

### Verified Row Counts
| Station | Year | Expected | Notes |
|---------|------|----------|-------|
| site_293 (Alandur, Chennai) | 2023 | 8,760 | 8,761 lines including header |
| site_293 (Alandur, Chennai) | 2024 | 8,784 | Leap year |

---

## Station ID Naming Convention

CPCB station IDs follow the format: `site_<number>`

Examples:
- `site_293` → Alandur Bus Depot, Chennai - CPCB
- `site_301` → Anand Vihar, Delhi - DPCC

The **filename pattern** is:
```
site_<ID>_<Station_Name_Title_Case>_<Frequency>.csv
```
Example: `site_293_Alandur_Bus_Depot_Chennai_CPCB_1Hr.csv`

---

## Frequency Codes
| Code | Meaning | API value |
|------|---------|-----------|
| `1H` | Hourly | `"1H"` |
| `1D` | Daily | `"1D"` |

The URL path uses `1Hr` (not `1H`): `/Raw_data/1Hr/...`

---

## Notes
- No API key or cookie required for `file-path` and `download-excel-file`
- Station metadata endpoints (`get-site-station-master-data-list`) require session auth
- For VAAYU pipeline: station discovery uses known CPCB station IDs from a curated mapping
- Rate limiting: implement 1-2 second delays between requests to be respectful to the server
