# VAAYU D3 Authoritative Dataset – Data Dictionary
**Dataset**: `vaayu_authoritative_joined_dataset.csv`
**Source**: CPCB CAAQMS PM2.5 + Open-Meteo/ERA5-seamless meteorology
**PM2.5 imputation**: NONE – only observed values
**AOD**: EXCLUDED

| Field | Meaning | Unit | Source | Timezone | Target/Predictor | Missing Handling |
|-------|---------|------|--------|----------|-----------------|------------------|
| canonical_city | VAAYU canonical city name | - | Config | - | Index | N/A |
| canonical_state | VAAYU canonical state | - | Config | - | Index | N/A |
| timestamp_ist | IST observation time | datetime | CPCB | Asia/Kolkata | Index | N/A |
| timestamp_utc | UTC observation time | datetime | CPCB | UTC | Join key | N/A |
| pm25_city_mean | City-level mean PM2.5 (arithmetic mean of eligible stations) | µg/m³ | CPCB CAAQMS | IST (stored as UTC) | **TARGET** | NaN = no observation |
| active_station_count | Number of stations contributing to city mean | count | CPCB CAAQMS | - | Metadata | 0 if no valid stations |
| temperature_2m | Air temperature at 2 m | °C | Open-Meteo ERA5-seamless | UTC | Predictor | ERA5 complete |
| relative_humidity_2m | Relative humidity at 2 m | % | Open-Meteo ERA5-seamless | UTC | Predictor | ERA5 complete |
| dew_point_2m | Dew point temperature at 2 m | °C | Open-Meteo ERA5-seamless | UTC | Predictor | ERA5 complete |
| wind_speed_10m | Wind speed at 10 m | km/h | Open-Meteo ERA5-seamless | UTC | Predictor | ERA5 complete |
| wind_direction_10m | Wind direction at 10 m | degrees | Open-Meteo ERA5-seamless | UTC | Predictor | ERA5 complete |
| surface_pressure | Surface pressure | hPa | Open-Meteo ERA5-seamless | UTC | Predictor | ERA5 complete |
| precipitation | Total precipitation | mm | Open-Meteo ERA5-seamless | UTC | Predictor | ERA5 complete |
| cloud_cover | Total cloud cover | % | Open-Meteo ERA5-seamless | UTC | Predictor | ERA5 complete |
| shortwave_radiation | Surface shortwave radiation | W/m² | Open-Meteo ERA5-seamless | UTC | Predictor | ERA5 complete |

## Notes
- **AOD is excluded** from all columns per VAAYU D3 methodology.
- **PM2.5 imputation is prohibited**. Rows with NaN pm25_city_mean are training gaps, not filled.
- **Timestamp convention**: all join operations use UTC; IST timestamps preserved for audit.
- **City aggregation rule**: arithmetic mean of valid (non-NaN) observed PM2.5 from eligible stations.
- **Eligibility threshold**: station-year must have ≥75% of expected hourly observations with valid PM2.5.
