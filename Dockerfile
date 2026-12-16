# Multi-stage Dockerfile for VAAYU project

# Stage 1: Python backend
FROM python:3.11-slim AS backend-builder

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend code
COPY backend/ ./backend/
COPY vaayu_ml/ ./vaayu_ml/
COPY server.ts .

# Expose FastAPI port
EXPOSE 8000

# Stage 2: Node.js frontend
FROM node:18-alpine AS frontend-builder

WORKDIR /app

# Copy frontend files
COPY package*.json ./
COPY tsconfig.json ./
COPY vite.config.ts ./
COPY index.html ./
COPY src/ ./src/
COPY public/ ./public/

# Install and build
RUN npm ci && npm run build

# Stage 3: Production image
FROM python:3.11-slim

WORKDIR /app

# Install Node for server
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend from builder
COPY --from=backend-builder /app/backend ./backend/
COPY --from=backend-builder /app/vaayu_ml ./vaayu_ml/

# Copy frontend build from builder
COPY --from=frontend-builder /app/dist ./dist/

# Copy server
COPY server.ts .
COPY package.json .

# Install Node dependencies for server only
RUN npm ci --production

# Environment variables
ENV PYTHONUNBUFFERED=1
ENV FASTAPI_HOST=0.0.0.0
ENV FASTAPI_PORT=8000
ENV REACT_APP_API_BASE=http://localhost:8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/api/health || exit 1

# Start server (serves both API and frontend)
CMD ["npm", "run", "dev"]
