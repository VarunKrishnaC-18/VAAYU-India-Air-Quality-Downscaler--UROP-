#!/bin/bash

# VAAYU Test Runner - Comprehensive Test Execution Script
# Run this from project root: ./scripts/run_tests.sh

set -e  # Exit on first error

echo "================================"
echo "VAAYU TEST SUITE - Full Validation"
echo "================================"
echo ""

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 1. Environment Check
echo -e "${BLUE}[1/5] Checking Environment...${NC}"
python --version
pip list | grep -E "pytest|pandas|numpy|xgboost|lightgbm"
echo ""

# 2. Model Metrics Tests
echo -e "${BLUE}[2/5] Running Model Metrics Tests...${NC}"
pytest tests/test_model_metrics.py -v --tb=short --color=yes || exit 1
echo ""

# 3. Feature Engineering Tests
echo -e "${BLUE}[3/5] Running Feature Engineering Tests...${NC}"
pytest tests/test_feature_engineering.py -v --tb=short --color=yes || exit 1
echo ""

# 4. Coverage Report
echo -e "${BLUE}[4/5] Generating Coverage Report...${NC}"
pytest tests/ --cov=backend --cov-report=term --cov-report=html --quiet
echo "Coverage report generated: htmlcov/index.html"
echo ""

# 5. Summary
echo -e "${BLUE}[5/5] Test Summary...${NC}"
pytest tests/ --co -q | wc -l | xargs echo "Total test items:"
echo ""

echo -e "${GREEN}✅ All Tests Completed Successfully!${NC}"
echo ""
echo "Next Steps:"
echo "1. Create React components (ModelMetricsPanel, NAQIDisplay, etc.)"
echo "2. Implement logging middleware"
echo "3. Add response caching for spatial maps"
echo ""
