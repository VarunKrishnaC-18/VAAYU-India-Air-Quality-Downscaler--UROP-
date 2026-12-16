# VAAYU Deployment Guide

## Production Deployment Across Cloud Platforms

---

## Table of Contents
1. [Railway (Recommended)](#railway)
2. [Google Cloud Run](#google-cloud-run)
3. [AWS Lambda](#aws-lambda)
4. [Vercel (Frontend)](#vercel)
5. [Docker Hub](#docker-hub)
6. [CI/CD Integration](#cicd-integration)

---

## Railway

Railway is ideal for this project: free tier, automatic deploys from GitHub, environment management, and 500 compute hours/month.

### 1. Prepare Repository

```bash
# Ensure .env.example has all required variables
# Ensure Dockerfile is in root
# Ensure docker-compose.yml is configured
git push origin main
```

### 2. Connect to Railway

1. Go to [railway.app](https://railway.app)
2. Click "New Project" → "Deploy from GitHub"
3. Authorize GitHub and select your repository
4. Click "Deploy Now"

### 3. Configure Environment Variables

In Railway dashboard:
- Click "Variables"
- Add environment variables from `.env.example`:
  ```
  FASTAPI_HOST=0.0.0.0
  FASTAPI_PORT=8000
  FASTAPI_DEBUG=False
  REACT_APP_API_BASE=https://your-railway-domain.railway.app
  LOG_LEVEL=INFO
  ```

### 4. Configure Build & Deploy Settings

**Build Command:**
```bash
pip install -r requirements.txt
npm install
npm run build
```

**Start Command:**
```bash
python -m uvicorn backend.main:app --host 0.0.0.0 --port $PORT
```

### 5. Enable Custom Domain (Optional)

- Click "Settings" → "Domains"
- Add custom domain or use Railway-assigned URL
- Update REACT_APP_API_BASE in frontend

### 6. Monitor Deployment

- View logs in Railway dashboard
- Check health: `https://your-domain/api/health`
- Access API docs: `https://your-domain/api/docs`

---

## Google Cloud Run

For serverless deployment with auto-scaling and pay-per-use pricing.

### 1. Prepare

```bash
# Install gcloud CLI
gcloud auth login
gcloud config set project YOUR_PROJECT_ID
```

### 2. Build & Push Image

```bash
# Build Docker image
docker build -t gcr.io/YOUR_PROJECT_ID/vaayu-backend .

# Push to Google Container Registry
docker push gcr.io/YOUR_PROJECT_ID/vaayu-backend
```

### 3. Deploy to Cloud Run

```bash
gcloud run deploy vaayu-backend \
  --image gcr.io/YOUR_PROJECT_ID/vaayu-backend \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --set-env-vars FASTAPI_HOST=0.0.0.0,FASTAPI_PORT=8080,FASTAPI_DEBUG=False
```

### 4. Get Service URL

```bash
gcloud run services describe vaayu-backend --region us-central1
```

### 5. Configure Frontend

Update `.env` in frontend:
```env
REACT_APP_API_BASE=https://vaayu-backend-xxxxx.run.app
```

---

## AWS Lambda

For serverless with AWS-specific services (RDS for database, S3 for storage).

### 1. Prepare Lambda Handler

Create `lambda_handler.py`:
```python
from mangum import Mangum
from backend.main import app

handler = Mangum(app)
```

### 2. Package Application

```bash
zip -r deployment.zip backend/ vaayu_ml/ lambda_handler.py requirements.txt
```

### 3. Deploy

1. Go to AWS Lambda console
2. Create function "vaayu-backend"
3. Upload `deployment.zip`
4. Set handler: `lambda_handler.handler`
5. Set environment variables
6. Configure API Gateway trigger

### 4. API Gateway

- Create REST API
- Link to Lambda function
- Deploy to stage: `prod`
- Get API endpoint: `https://xxxxx.execute-api.us-east-1.amazonaws.com/prod`

---

## Vercel (Frontend)

Deploy React app to Vercel for global CDN.

### 1. Prepare Frontend

```bash
# Ensure Dockerfile.frontend exists
# Build locally to test
npm run build
```

### 2. Connect to Vercel

```bash
# Install Vercel CLI
npm install -g vercel

# Deploy
vercel deploy --prod
```

Or via GitHub:
1. Go to [vercel.com](https://vercel.com)
2. "New Project" → Import from GitHub
3. Select repository
4. Set build command: `npm run build`
5. Set start command: `npm run dev`

### 3. Configure Environment

In Vercel project settings:
```env
VITE_API_BASE=https://your-backend-domain.com
```

### 4. Deploy

Click "Deploy" → automatic deployment on git push

---

## Docker Hub

Push images to Docker Hub for easy distribution.

### 1. Build Images

```bash
# Backend
docker build -t yourusername/vaayu-backend:latest .

# Frontend
docker build -f Dockerfile.frontend -t yourusername/vaayu-frontend:latest .
```

### 2. Push to Hub

```bash
docker login
docker push yourusername/vaayu-backend:latest
docker push yourusername/vaayu-frontend:latest
```

### 3. Use in Production

```bash
docker-compose -f docker-compose.prod.yml up
```

---

## CI/CD Integration

### GitHub Actions (Already Configured)

The `.github/workflows/ci-cd.yml` file runs:

**On every push:**
1. ✓ Python tests (pytest)
2. ✓ Linting (pylint, black)
3. ✓ Type checking (mypy)
4. ✓ Frontend build
5. ✓ Security scan (Trivy)
6. ✓ Docker image build
7. ✓ Auto-deploy to staging (Railway)

### Enable Auto-Deploy

In `.github/workflows/ci-cd.yml`, uncomment deploy step:

```yaml
- name: Deploy to Railway
  env:
    RAILWAY_TOKEN: ${{ secrets.RAILWAY_TOKEN }}
  run: |
    npm install -g @railway/cli
    railway up --service backend
```

### Setup Secrets

Go to GitHub repository → Settings → Secrets:

```
RAILWAY_TOKEN = <your-railway-api-token>
DOCKER_HUB_USERNAME = <username>
DOCKER_HUB_TOKEN = <access-token>
AWS_ACCESS_KEY_ID = <key>
AWS_SECRET_ACCESS_KEY = <secret>
```

---

## Performance Tuning

### FastAPI Optimization

```python
# Add to backend/main.py
from fastapi_cache2 import FastAPICache2
from fastapi_cache2.backends.redis import RedisBackend

# Cache responses for 5 minutes
@app.get("/api/predict/all-cities", response_cache_time=300)
async def predict_all_cities():
    ...
```

### Database Connection Pooling

```python
# Use connection pool for database
from sqlalchemy.pool import NullPool
engine = create_engine(DATABASE_URL, poolclass=NullPool)
```

### CDN Configuration

Use Cloudflare or similar for:
- Static file caching
- DDoS protection
- SSL/TLS termination

---

## Monitoring & Logging

### Structured Logging

```python
import json
import logging

# JSON logging for cloud platforms
logging.basicConfig(
    format='%(message)s',
    handlers=[
        logging.StreamHandler(),
    ]
)

logger = logging.getLogger()
logger.info(json.dumps({
    'timestamp': datetime.utcnow().isoformat(),
    'level': 'INFO',
    'message': 'Model prediction completed',
    'duration_ms': elapsed_time,
}))
```

### Health Checks

Railway/Cloud Run automatically checks:
```
GET /api/health
Response: {"status": "healthy", "model_loaded": true}
```

### Metrics

Track with Prometheus:
```python
from prometheus_client import Counter, Histogram, make_wsgi_app
from flask import Flask

prediction_count = Counter('predictions_total', 'Total predictions')
prediction_latency = Histogram('prediction_latency_seconds', 'Prediction latency')

@app.get("/api/predict/city/{city_name}")
async def predict_city(city_name: str):
    with prediction_latency.time():
        result = model.predict(...)
        prediction_count.inc()
    return result
```

---

## Security Checklist

- [ ] Set `FASTAPI_DEBUG=False` in production
- [ ] Use HTTPS (enforced by Railway, Cloud Run, etc.)
- [ ] Set CORS origins explicitly (not "*")
- [ ] Implement rate limiting (60 req/min default)
- [ ] Rotate API keys regularly
- [ ] Use environment variables for secrets (not hardcoded)
- [ ] Enable authentication for admin endpoints
- [ ] Scan dependencies for vulnerabilities (`safety check`)
- [ ] Use secrets manager (AWS Secrets Manager, Vault)
- [ ] Enable audit logging

---

## Cost Estimation

| Platform | Tier | Estimated Cost |
|----------|------|--------|
| **Railway** | Free | $0 (500 hrs/mo CPU) |
| Google Cloud Run | Compute | ~$2-5/mo (1M requests) |
| AWS Lambda | Compute | ~$1-3/mo (1M requests) |
| Vercel | Free | $0 (frontend) |
| **Total** | | **<$10/mo** |

---

## Troubleshooting

### Build Failures

```bash
# Check logs
gcloud run services describe vaayu-backend --region us-central1 --log

# Test locally
docker build -t test .
docker run -p 8000:8000 test
```

### Model Loading Issues

```bash
# Ensure vaayu_ml/ directory exists in image
docker exec <container_id> ls -la /app/vaayu_ml/

# Verify model file
docker exec <container_id> python -c "import joblib; joblib.load('/app/vaayu_ml/model_best.pkl')"
```

### CORS Errors

```python
# In backend/main.py
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://your-frontend-domain.com",
        "http://localhost:5173",  # Dev
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
```

---

## Scaling Strategy

### Horizontal Scaling
- Railway: Automatic with CPU/memory limits
- Cloud Run: Auto-scaling with concurrency settings
- AWS Lambda: Auto-scaling with reserved concurrency

### Vertical Scaling
- Increase memory/CPU allocation
- Use faster instance types
- Cache predictions (Redis)

### Database Optimization
- Add connection pooling
- Implement query caching
- Use read replicas for high-traffic scenarios

---

## Backup & Disaster Recovery

```bash
# Backup model artifacts
gsutil -m cp -r gs://vaayu-ml gs://vaayu-backup/

# Backup database
mysqldump -u root -p vaayu_db > backup.sql

# Test restore
docker run -v $(pwd)/backup.sql:/backup.sql mysql mysql < /backup.sql
```

---

**Last Updated:** May 2024  
**Deployment Status:** Production-Ready
