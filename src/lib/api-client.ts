import axios from 'axios';

const API_BASE = '/api';

export async function fetchStaticJson(path: string) {
    try {
        const res = await fetch(path, { cache: 'no-store' });
        if (!res.ok) {
            throw new Error(`Static fetch failed for ${path}: ${res.status}`);
        }
        return await res.json();
    } catch (e) {
        console.error(`Failed to load static file ${path}:`, e);
        return null;
    }
}

export async function getCitiesData() {
    try {
        const res = await axios.get(`${API_BASE}/cities`);
        return res.data;
    } catch (e) {
        console.warn('Backend /cities unavailable, loading verified static D5 city data.');
        return await fetchStaticJson('/vaayu_ml/city_predictions.json');
    }
}

export async function getMapData() {
    try {
        const res = await axios.get(`${API_BASE}/map`);
        return res.data;
    } catch (e) {
        console.warn('Backend /map unavailable, loading verified static D5 spatial map data.');
        return await fetchStaticJson('/vaayu_ml/spatial_map.geojson');
    }
}

export async function getMetricsData() {
    try {
        const res = await axios.get(`${API_BASE}/metrics`);
        return res.data;
    } catch (e) {
        console.warn('Backend /metrics unavailable, loading verified static D4.2 metrics.');
        return await fetchStaticJson('/vaayu_ml/model_metrics.json');
    }
}

export async function predictAQI(data: {
    temp_2m_c?: number;
    humidity_pct?: number;
    wind_speed_kmh?: number;
    latitude?: number;
    longitude?: number;
    temp?: number;
    humidity?: number;
    wind_speed?: number;
    lat?: number;
    lon?: number;
}) {
    try {
        const payload = {
            latitude: data.latitude ?? data.lat,
            longitude: data.longitude ?? data.lon,
            temp_2m_c: data.temp_2m_c ?? data.temp,
            humidity_pct: data.humidity_pct ?? data.humidity,
            wind_speed_kmh: data.wind_speed_kmh ?? data.wind_speed,
        };
        const res = await axios.post(`${API_BASE}/predict`, payload);
        return res.data;
    } catch (e) {
        console.error('Backend /predict unavailable or input invalid:', e);
        // Explicit failure state: Never masquerade heuristic values as model predictions
        return {
            error: 'VAAYU prediction data unavailable.',
            pm25: null,
            source: 'unavailable'
        };
    }
}
