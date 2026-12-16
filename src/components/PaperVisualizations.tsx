import React, { useState, useEffect } from 'react';
import {
  BarChart, Bar, LineChart, Line, ScatterChart, Scatter, XAxis, YAxis,
  CartesianGrid, Tooltip, Legend, ResponsiveContainer, Cell, ComposedChart, ReferenceLine
} from 'recharts';
import { fetchStaticJson } from '../lib/api-client';

interface ModelMetrics {
  best_model: string;
  models: Record<string, { train: { r2: number; rmse: number; mae: number }; test: { r2: number; rmse: number; mae: number } }>;
  dataset: { train_size: number; test_size: number; n_features: number };
}

interface FeatureImportance {
  feature: string;
  importance: number;
}

interface CityPrediction {
  city: string;
  lat: number;
  lon: number;
  pm25_predicted: number;
  pm25_actual?: number;
  aqi: number;
  category: string;
  date: string;
}

interface SpatialPoint {
  type: string;
  geometry: {
    type: string;
    coordinates: [number, number];
  };
  properties: {
    pm25: number;
    category: string;
  };
}

export const PaperVisualizations: React.FC = () => {
  const [modelMetrics, setModelMetrics] = useState<ModelMetrics | null>(null);
  const [features, setFeatures] = useState<FeatureImportance[]>([]);
  const [cities, setCities] = useState<CityPrediction[]>([]);
  const [spatialData, setSpatialData] = useState<SpatialPoint[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const loadData = async () => {
      try {
        setLoading(true);
        setError(null);
        
        const [metricsData, featureData, citiesData, spatialMapData] = await Promise.all([
          fetchStaticJson('/vaayu_ml/model_metrics.json'),
          fetchStaticJson('/vaayu_ml/feature_importance.json'),
          fetchStaticJson('/vaayu_ml/city_predictions.json'),
          fetchStaticJson('/vaayu_ml/spatial_map.geojson'),
        ]);

        if (!metricsData || !featureData || !citiesData) {
          throw new Error('Failed to load required data files');
        }

        setModelMetrics(metricsData);
        const featureRows = Array.isArray(featureData)
          ? featureData
          : Object.entries(featureData.feature_importance ?? {}).map(([feature, value]: [string, any]) => ({
              feature,
              importance: value.importance,
            }));
        setFeatures(featureRows.filter((f: FeatureImportance) => f.importance > 0).slice(0, 15));
        setCities(Array.isArray(citiesData) ? citiesData : []);
        
        if (spatialMapData && spatialMapData.features && Array.isArray(spatialMapData.features)) {
          setSpatialData(spatialMapData.features);
        }
      } catch (error) {
        console.error('Error loading visualization data:', error);
        setError(`Error loading data: ${error instanceof Error ? error.message : 'Unknown error'}`);
      } finally {
        setLoading(false);
      }
    };

    loadData();
  }, []);

  if (loading) {
    return (
      <div className="flex items-center justify-center h-screen">
        <div className="text-gray-600">Loading visualizations...</div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex items-center justify-center h-screen">
        <div className="bg-red-50 border border-red-200 rounded p-4">
          <p className="text-red-800 font-semibold">Error Loading Visualizations</p>
          <p className="text-red-600 text-sm mt-2">{error}</p>
        </div>
      </div>
    );
  }

  // Prepare data for Model Comparison Graph
  const modelComparisonData = modelMetrics
    ? [
        {
          metric: 'R² Score',
          XGBoost: modelMetrics.models.XGBoost.test.r2,
          RandomForest: modelMetrics.models.RandomForest.test.r2,
          LightGBM: modelMetrics.models.LightGBM.test.r2,
        },
        {
          metric: 'RMSE',
          XGBoost: modelMetrics.models.XGBoost.test.rmse,
          RandomForest: modelMetrics.models.RandomForest.test.rmse,
          LightGBM: modelMetrics.models.LightGBM.test.rmse,
        },
        {
          metric: 'MAE',
          XGBoost: modelMetrics.models.XGBoost.test.mae,
          RandomForest: modelMetrics.models.RandomForest.test.mae,
          LightGBM: modelMetrics.models.LightGBM.test.mae,
        },
      ]
    : [];

  // Prepare data for Predicted vs Actual
  const predictedVsActualData = cities.filter((city) => Number.isFinite(city.pm25_actual)).map((city) => ({
    city: city.city,
    predicted: city.pm25_predicted,
    actual: city.pm25_actual,
  }));

  // Create diagonal line data for "perfect prediction"
  const maxPM25 = Math.max(...predictedVsActualData.map(d => Math.max(d.actual, d.predicted)), 100);
  const diagonalLineData = [
    { actual: 0, predicted: 0, type: 'diagonal' },
    { actual: maxPM25, predicted: maxPM25, type: 'diagonal' },
  ];

  // Prepare data for Feature Importance
  const featureImportanceData = features.map((f) => ({
    feature: f.feature.charAt(0).toUpperCase() + f.feature.slice(1).replace(/_/g, ' '),
    importance: parseFloat((f.importance * 100).toFixed(2)),
  }));

  // Prepare data for Spatial Distribution
  const spatialSampleStride = Math.max(1, Math.floor(spatialData.length / 3000));
  const spatialDistributionData = spatialData
    .filter((_, index) => index % spatialSampleStride === 0)
    .map((point, idx) => ({
    id: idx,
    lat: point.geometry.coordinates[1],
    lon: point.geometry.coordinates[0],
    pm25: point.properties.pm25,
    category: point.properties.category,
  }));

  const COLORS = {
    XGBoost: '#3b82f6',
    RandomForest: '#10b981',
    LightGBM: '#f59e0b',
  };

  const getCategoryColor = (pm25: number): string => {
    if (pm25 <= 30) return '#10b981'; // Good
    if (pm25 <= 60) return '#fbbf24'; // Moderate
    if (pm25 <= 90) return '#f97316'; // Poor
    if (pm25 <= 120) return '#ef4444'; // Very Poor
    return '#7f1d1d'; // Severe
  };

  const formatNumericValue = (value: unknown, digits = 2) => {
    const numericValue = Number(value);
    return Number.isFinite(numericValue) ? numericValue.toFixed(digits) : '0.00';
  };

  return (
    <div className="w-full bg-gradient-to-br from-slate-50 to-slate-100 p-8">
      <div className="max-w-7xl mx-auto space-y-12">
        {/* Header */}
        <div className="text-center mb-10">
          <h1 className="text-4xl font-bold text-gray-900 mb-2">Paper Research Visualizations</h1>
          <p className="text-lg text-gray-600">VAAYU India Air Quality Downscaler - Real Model Data</p>
          {modelMetrics && (
            <p className="text-sm text-gray-500 mt-2">
              Training Samples: {modelMetrics.dataset.train_size} |
              Test Samples: {modelMetrics.dataset.test_size}
            </p>
          )}
        </div>

        {/* Fig 1: Model Comparison Graph */}
        <div className="bg-white rounded-xl shadow-lg p-8">
          <div className="mb-6">
            <h2 className="text-2xl font-bold text-gray-900">Figure 1: Model Performance Comparison</h2>
            <p className="text-sm text-gray-600 mt-1">
              Comparison of three machine learning models: XGBoost, Random Forest, and LightGBM on validation metrics
            </p>
          </div>
          <ResponsiveContainer width="100%" height={400}>
            <BarChart data={modelComparisonData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
              <XAxis dataKey="metric" />
              <YAxis />
              <ReferenceLine y={0} stroke="#334155" strokeDasharray="4 4" />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#f9fafb',
                  border: '1px solid #e5e7eb',
                  borderRadius: '8px',
                }}
                formatter={(value) => formatNumericValue(value)}
              />
              <Legend />
              <Bar dataKey="XGBoost" fill={COLORS.XGBoost} radius={[8, 8, 0, 0]} />
              <Bar dataKey="RandomForest" fill={COLORS.RandomForest} radius={[8, 8, 0, 0]} />
              <Bar dataKey="LightGBM" fill={COLORS.LightGBM} radius={[8, 8, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
          <div className="mt-6 grid grid-cols-3 gap-4 text-sm">
            <div className="bg-blue-50 p-3 rounded">
              <p className="font-semibold text-blue-900">XGBoost (Best Model)</p>
              <p className="text-gray-600">R²: {modelMetrics?.models.XGBoost.test.r2.toFixed(4)} | RMSE: {modelMetrics?.models.XGBoost.test.rmse.toFixed(2)}</p>
            </div>
            <div className="bg-green-50 p-3 rounded">
              <p className="font-semibold text-green-900">Random Forest</p>
              <p className="text-gray-600">R²: {modelMetrics?.models.RandomForest.test.r2.toFixed(4)} | RMSE: {modelMetrics?.models.RandomForest.test.rmse.toFixed(2)}</p>
            </div>
            <div className="bg-amber-50 p-3 rounded">
              <p className="font-semibold text-amber-900">LightGBM</p>
              <p className="text-gray-600">R²: {modelMetrics?.models.LightGBM.test.r2.toFixed(4)} | RMSE: {modelMetrics?.models.LightGBM.test.rmse.toFixed(2)}</p>
            </div>
          </div>
        </div>

        {/* Fig 2: Predicted vs Actual Plot */}
        <div className="bg-white rounded-xl shadow-lg p-8">
          <div className="mb-6">
            <h2 className="text-2xl font-bold text-gray-900">Figure 2: Predicted vs Actual PM2.5 Concentration</h2>
            <p className="text-sm text-gray-600 mt-1">
              Scatter plot showing model predictions versus actual PM2.5 measurements across {cities.length} cities. The red dashed line represents perfect prediction accuracy.
            </p>
          </div>
          <ResponsiveContainer width="100%" height={400}>
            <ComposedChart margin={{ top: 20, right: 20, bottom: 60, left: 60 }} data={diagonalLineData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
              <XAxis 
                type="number" 
                dataKey="actual" 
                name="Actual PM2.5"
                label={{ value: 'Actual PM2.5 (µg/m³)', position: 'bottom', offset: 10 }}
                domain={[0, maxPM25]}
              />
              <YAxis 
                type="number" 
                name="Predicted PM2.5"
                label={{ value: 'Predicted PM2.5 (µg/m³)', angle: -90, position: 'insideLeft' }}
                domain={[0, maxPM25]}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#f9fafb',
                  border: '1px solid #e5e7eb',
                  borderRadius: '8px',
                }}
                cursor={{ strokeDasharray: '3 3' }}
                formatter={(value) => formatNumericValue(value)}
                labelFormatter={(label) => `Actual: ${formatNumericValue(label)}`}
              />
              <Legend />
              <Line
                dataKey="predicted"
                type="monotone"
                stroke="#ef4444"
                strokeDasharray="5 5"
                name="Perfect Prediction"
                dot={false}
                isAnimationActive={false}
              />
              <Scatter
                name="Cities"
                data={predictedVsActualData}
                fill="#3b82f6"
                fillOpacity={0.6}
              />
            </ComposedChart>
          </ResponsiveContainer>
          <div className="mt-6 grid grid-cols-2 gap-4 text-sm">
            <div className="bg-blue-50 p-3 rounded">
              <p className="font-semibold text-blue-900">Mean Predicted</p>
              <p className="text-lg text-blue-600">
                {predictedVsActualData.length > 0 
                  ? (predictedVsActualData.reduce((sum, d) => sum + d.predicted, 0) / predictedVsActualData.length).toFixed(2)
                  : '0.00'
                } µg/m³
              </p>
            </div>
            <div className="bg-green-50 p-3 rounded">
              <p className="font-semibold text-green-900">Mean Actual</p>
              <p className="text-lg text-green-600">
                {predictedVsActualData.length > 0
                  ? (predictedVsActualData.reduce((sum, d) => sum + d.actual, 0) / predictedVsActualData.length).toFixed(2)
                  : '0.00'
                } µg/m³
              </p>
            </div>
          </div>
        </div>

        {/* Fig 3: Feature Importance Graph */}
        <div className="bg-white rounded-xl shadow-lg p-8">
          <div className="mb-6">
            <h2 className="text-2xl font-bold text-gray-900">Figure 3: Feature Importance Analysis</h2>
            <p className="text-sm text-gray-600 mt-1">
              Top 15 features contributing to PM2.5 predictions (XGBoost model)
            </p>
          </div>
          <ResponsiveContainer width="100%" height={500}>
            <BarChart
              data={featureImportanceData}
              layout="vertical"
              margin={{ top: 5, right: 30, left: 150, bottom: 5 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
              <XAxis type="number" />
              <YAxis dataKey="feature" type="category" width={140} />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#f9fafb',
                  border: '1px solid #e5e7eb',
                  borderRadius: '8px',
                }}
                formatter={(value) => `${formatNumericValue(value)}%`}
              />
              <Bar dataKey="importance" fill="#8b5cf6" radius={[0, 8, 8, 0]}>
                {featureImportanceData.map((entry, index) => (
                  <Cell key={`cell-${index}`} fill={`hsl(${index * 12}, 70%, 60%)`} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
          <div className="mt-6 p-4 bg-purple-50 rounded-lg">
            <p className="text-sm text-gray-700">
              <span className="font-semibold">Total Features: {modelMetrics?.dataset.n_features}</span>
              <br />
              Ranked model-native gain importance from the trained XGBoost estimator (not SHAP attribution).
            </p>
          </div>
        </div>

        {/* Fig 4: Spatial Air Quality Map */}
        <div className="bg-white rounded-xl shadow-lg p-8">
          <div className="mb-6">
            <h2 className="text-2xl font-bold text-gray-900">Figure 4: Spatial Air Quality Distribution</h2>
            <p className="text-sm text-gray-600 mt-1">
              Geographic distribution of PM2.5 concentrations across monitoring locations in India
            </p>
          </div>
          
          {/* Spatial Heat Map */}
          <div className="mb-8">
            <ResponsiveContainer width="100%" height={400}>
              <ScatterChart margin={{ top: 20, right: 20, bottom: 60, left: 60 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                <XAxis 
                  type="number" 
                  dataKey="lon" 
                  name="Longitude" 
                  label={{ value: 'Longitude (°E)', position: 'bottom', offset: 10 }}
                />
                <YAxis 
                  type="number" 
                  dataKey="lat" 
                  name="Latitude"
                  label={{ value: 'Latitude (°N)', angle: -90, position: 'insideLeft' }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#f9fafb',
                    border: '1px solid #e5e7eb',
                    borderRadius: '8px',
                  }}
                  formatter={(value: any) => {
                    if (typeof value === 'number' && value > 30) {
                      return `${value.toFixed(2)} µg/m³`;
                    }
                    return value;
                  }}
                  labelFormatter={(label) => `Location: ${label}`}
                />
                <Scatter
                  name="PM2.5 Concentration"
                  data={spatialDistributionData}
                  fill="#3b82f6"
                  fillOpacity={0.7}
                >
                  {spatialDistributionData.map((entry, index) => (
                    <Cell key={`cell-${index}`} fill={getCategoryColor(entry.pm25)} />
                  ))}
                </Scatter>
              </ScatterChart>
            </ResponsiveContainer>
          </div>

          {/* Air Quality Categories Legend */}
          <div className="grid grid-cols-5 gap-4">
            <div className="flex items-center gap-2 p-3 bg-green-50 rounded">
              <div className="w-4 h-4 rounded bg-green-500"></div>
              <span className="text-sm font-medium">Good (&le;30)</span>
            </div>
            <div className="flex items-center gap-2 p-3 bg-yellow-50 rounded">
              <div className="w-4 h-4 rounded bg-yellow-400"></div>
              <span className="text-sm font-medium">Moderate (31-60)</span>
            </div>
            <div className="flex items-center gap-2 p-3 bg-orange-50 rounded">
              <div className="w-4 h-4 rounded bg-orange-500"></div>
              <span className="text-sm font-medium">Poor (61-90)</span>
            </div>
            <div className="flex items-center gap-2 p-3 bg-red-50 rounded">
              <div className="w-4 h-4 rounded bg-red-500"></div>
              <span className="text-sm font-medium">V. Poor (91-120)</span>
            </div>
            <div className="flex items-center gap-2 p-3 bg-purple-50 rounded">
              <div className="w-4 h-4 rounded bg-red-900"></div>
              <span className="text-sm font-medium">Severe (&gt;120)</span>
            </div>
          </div>

          {/* Statistics */}
          <div className="mt-8 grid grid-cols-4 gap-4">
            <div className="bg-gradient-to-br from-blue-50 to-blue-100 p-4 rounded-lg">
              <p className="text-sm text-gray-600">Cities Covered</p>
              <p className="text-2xl font-bold text-blue-900">{cities.length}</p>
            </div>
            <div className="bg-gradient-to-br from-purple-50 to-purple-100 p-4 rounded-lg">
              <p className="text-sm text-gray-600">Monitoring Points</p>
              <p className="text-2xl font-bold text-purple-900">{spatialDistributionData.length}+</p>
            </div>
            <div className="bg-gradient-to-br from-orange-50 to-orange-100 p-4 rounded-lg">
              <p className="text-sm text-gray-600">Max PM2.5</p>
              <p className="text-2xl font-bold text-orange-900">
                {spatialDistributionData.length > 0 
                  ? Math.max(...spatialDistributionData.map(d => d.pm25)).toFixed(1)
                  : 'N/A'
                } µg/m³
              </p>
            </div>
            <div className="bg-gradient-to-br from-green-50 to-green-100 p-4 rounded-lg">
              <p className="text-sm text-gray-600">Min PM2.5</p>
              <p className="text-2xl font-bold text-green-900">
                {spatialDistributionData.length > 0 
                  ? Math.min(...spatialDistributionData.map(d => d.pm25)).toFixed(1)
                  : 'N/A'
                } µg/m³
              </p>
            </div>
          </div>
        </div>

        {/* Data Summary */}
        <div className="bg-gradient-to-r from-blue-900 to-blue-700 text-white rounded-xl p-8">
          <h3 className="text-xl font-bold mb-4">Research Data Summary</h3>
          <div className="grid grid-cols-2 gap-6 text-sm">
            <div>
              <p className="font-semibold mb-2">Model Configuration</p>
              <ul className="space-y-1 text-blue-100">
                <li>• Best Model: {modelMetrics?.best_model}</li>
                <li>• Training Samples: {modelMetrics?.dataset.train_size}</li>
                <li>• Test Samples: {modelMetrics?.dataset.test_size}</li>
                <li>• Total Features: {modelMetrics?.dataset.n_features}</li>
              </ul>
            </div>
            <div>
              <p className="font-semibold mb-2">Data Snapshot</p>
              <ul className="space-y-1 text-blue-100">
                <li>• Cities Analyzed: {cities.length}</li>
                <li>• Target Variable: PM2.5</li>
                <li>• Data Date: Current artifact snapshot</li>
                <li>• Geographic Focus: All India</li>
              </ul>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
