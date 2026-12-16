# VAAYU Air Quality Downscaler - Setup Guide

## Prerequisites

- **Python 3.11+** (recommended 3.11.x)
- **Git**
- **Node.js 18+** (for frontend)
- **Conda** (recommended for reproducibility) OR **pip + venv**

---

## Option 1: Conda Setup (Recommended for Reproducibility)

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/VAAYU-India-Air-Quality-Downscaler.git
cd VAAYU-India-Air-Quality-Downscaler
```

### 2. Create Conda Environment

```bash
conda env create -f environment.yml
conda activate vaayu-air-quality
```

### 3. Verify Installation

```bash
python --version  # Should be 3.11.x
pip list | grep -E "fastapi|xgboost|lightgbm|shap"
```

---

## Option 2: venv + pip Setup (For Quick Testing)

### 1. Clone Repository

```bash
git clone https://github.com/yourusername/VAAYU-India-Air-Quality-Downscaler.git
cd VAAYU-India-Air-Quality-Downscaler
```

### 2. Create Virtual Environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate  # On macOS/Linux
# or
.venv\Scripts\activate  # On Windows
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Verify Installation

```bash
python --version
pip list | grep -E "fastapi|xgboost"
```

---

## Environment Variables

### 1. Create `.env` File

Copy the example file and customize:

```bash
cp .env.example .env
```

### 2. Configure `.env`

```env
# API Keys
OPENAQ_API_KEY=your_key_here
ERA5_API_KEY=your_key_here

# Paths
ML_DIR=./vaayu_ml
TRAINING_DIR=./backend/training

# API Configuration
FASTAPI_HOST=0.0.0.0
FASTAPI_PORT=8000
FASTAPI_DEBUG=False

# Frontend
REACT_APP_API_BASE=http://localhost:8000
```

---

## Backend Setup

### 1. Install Backend Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download/Prepare Training Data

```bash
# Option A: Use pre-existing training data (if available)
ls vaayu_ml/training_data.csv

# Option B: Generate fresh training data
python backend/training/fetch_data.py
python backend/training/feature_engineering.py
```

### 3. Train Models

```bash
python backend/training/train_models.py
```

Expected output:
- `vaayu_ml/model_xgboost.pkl` (best model)
- `vaayu_ml/model_lgb.pkl`
- `vaayu_ml/model_rf.pkl`
- `vaayu_ml/scaler.pkl`
- `vaayu_ml/model_metrics.json` (R², RMSE, MAE)
- `vaayu_ml/feature_importance.json` (SHAP values)

### 4. Run FastAPI Backend

```bash
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

**Output:**
```
INFO:     Uvicorn running on http://0.0.0.0:8000
INFO:     API docs available at http://0.0.0.0:8000/docs
```

Visit http://localhost:8000/docs for interactive API documentation.

---

## Frontend Setup

### 1. Install Node Dependencies

```bash
npm install
```

### 2. Start Development Server

```bash
npm run dev
```

Expected output:
```
VITE v6.2.0  ready in 123 ms

➜  Local:   http://localhost:5173/
```

### 3. Build for Production

```bash
npm run build
```

Output: `dist/` folder

---

## Docker Setup (All-in-One)

### 1. Build Docker Images

```bash
docker-compose build
```

### 2. Start Services

```bash
docker-compose up
```

**Services will be available at:**
- Frontend: http://localhost:3000
- Backend API: http://localhost:8000
- API Docs: http://localhost:8000/docs

### 3. Stop Services

```bash
docker-compose down
```

---

## Training Pipeline Workflow

### 1. Fetch Data from OpenAQ + ERA5

```bash
python backend/training/fetch_data.py --start-date 2024-01-01 --end-date 2024-03-31 --cities 25
```

**Output:** `backend/training/raw_data.csv`

### 2. Perform Feature Engineering

```bash
python backend/training/feature_engineering.py
```

**Output:** `vaayu_ml/training_data.csv` (with 27 engineered features)

### 3. Train All Models

```bash
python backend/training/train_models.py --test-size 0.2 --random-state 42
```

**Output:**
- Model pickles (`.pkl`)
- Training/test metrics
- Feature importance (SHAP)

### 4. Evaluate Models

```bash
python backend/training/evaluate_models.py
```

**Output:** Model comparison table (Table 5 from paper)

### 5. Generate Spatial Predictions

```bash
python backend/training/generate_artifacts.py
```

**Output:** `vaayu_ml/spatial_map.geojson` (3,364 points at 0.5° resolution)

---

## Running Tests

### 1. Unit Tests

```bash
pytest tests/ -v
```

### 2. With Coverage Report

```bash
pytest tests/ --cov=backend --cov-report=html
# Open htmlcov/index.html in browser
```

### 3. Specific Test File

```bash
pytest tests/test_model_metrics.py -v
```

---

## Troubleshooting

### Issue: Import Error for `xgboost`

**Solution:** Ensure you've activated the virtual environment or conda environment
```bash
source .venv/bin/activate  # venv
# or
conda activate vaayu-air-quality  # conda
```

### Issue: FastAPI Port Already in Use

**Solution:** Use a different port
```bash
python -m uvicorn backend.main:app --port 8001
```

### Issue: Module Not Found `backend.main`

**Solution:** Ensure you're running from the project root directory
```bash
cd /path/to/VAAYU-India-Air-Quality-Downscaler
python -m uvicorn backend.main:app --reload
```

### Issue: CORS Errors in Frontend

**Solution:** Ensure backend is running and `.env` has correct `REACT_APP_API_BASE`
```env
REACT_APP_API_BASE=http://localhost:8000
```

### Issue: Data Fetch Fails (OpenAQ/ERA5)

**Solution:** Check API credentials in `.env` and verify network connectivity
```bash
python backend/training/fetch_data.py --dry-run  # Test without writing
```

---

## Verification Checklist

After setup, verify everything works:

- [ ] Backend starts without errors: `uvicorn backend.main:app --reload`
- [ ] API docs accessible: http://localhost:8000/docs
- [ ] Frontend builds: `npm run build`
- [ ] All tests pass: `pytest tests/ -v`
- [ ] Models loaded correctly: Check `vaayu_ml/` folder contents
- [ ] Spatial GeoJSON generated: `vaayu_ml/spatial_map.geojson` exists
- [ ] Predictions computed: `vaayu_ml/city_predictions.json` exists

---

## Next Steps

1. **Review Paper:** Read the IEEE paper for detailed methodology
2. **Explore API:** Visit http://localhost:8000/docs for endpoint documentation
3. **Check Results:** Verify model metrics match Table 5 in paper
4. **Deploy:** Follow `docs/DEPLOYMENT.md` for production deployment

---

## Documentation References

- **API Endpoints:** See `docs/API_ENDPOINTS.md`
- **Methodology Details:** See `docs/METHODOLOGY.md`
- **Deployment Guide:** See `docs/DEPLOYMENT.md`
- **Troubleshooting:** See below or check issues on GitHub

---

## Support

For issues or questions:
1. Check existing GitHub issues
2. Review the paper methodology section
3. Contact: vk5479@srmist.edu.in

---

**Last Updated:** May 2026
**Python Version:** 3.11+
**Framework Versions:** FastAPI 0.115, React 19, XGBoost 2.1
