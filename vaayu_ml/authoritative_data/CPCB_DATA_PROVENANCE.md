# CPCB Data Provenance

## Source
CPCB CAAQMS Data Repository

## Station Eligibility Rule (VAAYU Methodology)
A station-year is eligible if it has ≥75% of the expected annual hourly observations with valid (observed, non-imputed) PM2.5 readings.

- 2023 threshold: ≥6,570 valid hourly PM2.5 rows (75% × 8,760)
- 2024 threshold: ≥6,588 valid hourly PM2.5 rows (75% × 8,784)

This is a **VAAYU methodology choice**, not a CPCB requirement.

## Permitted Operators
CPCB, SPCB, PCC and state equivalents.

## PM2.5 Physical Bounds
0 < pm25 ≤ 1000 µg/m³

## Imputation Policy
NONE. No PM2.5 values are imputed.

## AOD Policy
EXCLUDED. No AOD data used.

## Excluded Sources
OpenAQ PM2.5, Kaggle PM2.5, synthetic satellite data.
