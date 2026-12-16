import React, { useEffect, useMemo, useState } from 'react';
import L from 'leaflet';
import { MapContainer, TileLayer, GeoJSON, CircleMarker, Tooltip, useMap } from 'react-leaflet';

export type MapFilter = 'all' | 'healthy' | 'moderate' | 'severe';

export interface CanonicalCity {
  city: string;
  state: string;
  lat: number;
  lon: number;
  pm25_predicted?: number | null;
  pm25_observed?: number | null;
  aqi?: number | null;
  category?: string;
}

export const CANONICAL_CITIES: CanonicalCity[] = [
  { city: 'Agartala', state: 'Tripura', lat: 23.8315, lon: 91.2868, pm25_predicted: 60.47, pm25_observed: 42.96 },
  { city: 'Ahmedabad', state: 'Gujarat', lat: 23.0225, lon: 72.5714, pm25_predicted: 55.90, pm25_observed: 51.90 },
  { city: 'Bengaluru', state: 'Karnataka', lat: 12.9716, lon: 77.5946, pm25_predicted: 37.94, pm25_observed: 19.51 },
  { city: 'Bhopal', state: 'Madhya Pradesh', lat: 23.2599, lon: 77.4126, pm25_predicted: 76.65, pm25_observed: 62.50 },
  { city: 'Bhubaneswar', state: 'Odisha', lat: 20.2961, lon: 85.8245, pm25_predicted: 62.24, pm25_observed: 73.50 },
  { city: 'Chandigarh', state: 'Chandigarh', lat: 30.7333, lon: 76.7794, pm25_predicted: 72.93, pm25_observed: 151.66 },
  { city: 'Chennai', state: 'Tamil Nadu', lat: 13.0827, lon: 80.2707, pm25_predicted: 33.88, pm25_observed: 18.38 },
  { city: 'Dehradun', state: 'Uttarakhand', lat: 30.3165, lon: 78.0322, pm25_predicted: 32.54, pm25_observed: 52.27 },
  { city: 'Delhi', state: 'NCT of Delhi', lat: 28.6139, lon: 77.2090, pm25_predicted: 226.96, pm25_observed: 344.99 },
  { city: 'Gangtok', state: 'Sikkim', lat: 27.3389, lon: 88.6065, pm25_predicted: 6.47, pm25_observed: null },
  { city: 'Gurugram', state: 'Haryana', lat: 28.4595, lon: 77.0266, pm25_predicted: 203.95, pm25_observed: 130.04 },
  { city: 'Guwahati', state: 'Assam', lat: 26.1445, lon: 91.7362, pm25_predicted: 51.13, pm25_observed: 25.38 },
  { city: 'Hyderabad', state: 'Telangana', lat: 17.3850, lon: 78.4867, pm25_predicted: 44.08, pm25_observed: 43.37 },
  { city: 'Jaipur', state: 'Rajasthan', lat: 26.9124, lon: 75.7873, pm25_predicted: 111.47, pm25_observed: 64.48 },
  { city: 'Kolkata', state: 'West Bengal', lat: 22.5726, lon: 88.3639, pm25_predicted: 52.92, pm25_observed: 77.22 },
  { city: 'Lucknow', state: 'Uttar Pradesh', lat: 26.8467, lon: 80.9462, pm25_predicted: 65.01, pm25_observed: 142.87 },
  { city: 'Mumbai', state: 'Maharashtra', lat: 19.0760, lon: 72.8777, pm25_predicted: 53.96, pm25_observed: 52.10 },
  { city: 'Patna', state: 'Bihar', lat: 25.5941, lon: 85.1376, pm25_predicted: 87.72, pm25_observed: 119.73 },
  { city: 'Raipur', state: 'Chhattisgarh', lat: 21.2514, lon: 81.6296, pm25_predicted: 40.60, pm25_observed: 11.44 },
  { city: 'Shillong', state: 'Meghalaya', lat: 25.5788, lon: 91.8933, pm25_predicted: 14.92, pm25_observed: null },
  { city: 'Thiruvananthapuram', state: 'Kerala', lat: 8.5241, lon: 76.9366, pm25_predicted: 24.27, pm25_observed: 22.93 },
  { city: 'Visakhapatnam', state: 'Andhra Pradesh', lat: 17.6868, lon: 83.2185, pm25_predicted: 51.77, pm25_observed: 93.50 },
];

export const CITY_TO_STATE: Record<string, string> = {
  'Agartala': 'Tripura',
  'Ahmedabad': 'Gujarat',
  'Bengaluru': 'Karnataka',
  'Bhopal': 'Madhya Pradesh',
  'Bhubaneswar': 'Odisha',
  'Chandigarh': 'Chandigarh',
  'Chennai': 'Tamil Nadu',
  'Dehradun': 'Uttarakhand',
  'Delhi': 'NCT of Delhi',
  'Gangtok': 'Sikkim',
  'Gurugram': 'Haryana',
  'Guwahati': 'Assam',
  'Hyderabad': 'Telangana',
  'Jaipur': 'Rajasthan',
  'Kolkata': 'West Bengal',
  'Lucknow': 'Uttar Pradesh',
  'Mumbai': 'Maharashtra',
  'Patna': 'Bihar',
  'Raipur': 'Chhattisgarh',
  'Shillong': 'Meghalaya',
  'Thiruvananthapuram': 'Kerala',
  'Visakhapatnam': 'Andhra Pradesh'
};

type SpatialLeafletMapProps = {
  geoJsonData: any | null;
  filter: MapFilter;
  resolution?: 'coarse' | 'fine';
  selectedCityName?: string;
  selectedCityCenter?: { lat: number; lon: number } | null;
  cities?: any[];
  onSelectCity?: (cityName: string) => void;
};

const getColor = (pm25: number) => {
  if (pm25 <= 50) return '#22c55e'; // Healthy
  if (pm25 <= 100) return '#facc15'; // Moderate
  if (pm25 <= 150) return '#f97316'; // Poor
  return '#ef4444'; // Severe
};

const getCategory = (pm25: number) => {
  if (pm25 <= 50) return 'Healthy';
  if (pm25 <= 100) return 'Moderate';
  if (pm25 <= 150) return 'Poor';
  return 'Severe';
};

const matchesFilter = (pm25: number, filter: MapFilter) => {
  if (filter === 'all') return true;
  if (filter === 'healthy') return pm25 <= 50;
  if (filter === 'moderate') return pm25 > 50 && pm25 <= 150;
  return pm25 > 150;
};

const pointToCellPolygonFeature = (feature: any, halfCell: number) => {
  const [lon, lat] = feature?.geometry?.coordinates || [];
  if (!Number.isFinite(lon) || !Number.isFinite(lat)) return null;

  return {
    ...feature,
    geometry: {
      type: 'Polygon',
      coordinates: [[
        [lon - halfCell, lat - halfCell],
        [lon + halfCell, lat - halfCell],
        [lon + halfCell, lat + halfCell],
        [lon - halfCell, lat + halfCell],
        [lon - halfCell, lat - halfCell],
      ]],
    },
    properties: {
      ...(feature?.properties || {}),
      _sourceType: 'point-grid',
      center_lon: lon,
      center_lat: lat,
    },
  };
};

const getRepresentativeCoordinates = (feature: any) => {
  const geometry = feature?.geometry;
  if (!geometry) return null;

  if (geometry.type === 'Point') {
    const [lon, lat] = geometry.coordinates;
    return { lat: Number(lat), lon: Number(lon) };
  }

  if (geometry.type === 'Polygon' && Array.isArray(geometry.coordinates?.[0])) {
    const ring = geometry.coordinates[0];
    if (!ring.length) return null;
    const [sumLon, sumLat] = ring.reduce(
      (acc: [number, number], coord: [number, number]) => [acc[0] + Number(coord[0]), acc[1] + Number(coord[1])],
      [0, 0]
    );
    return { lat: sumLat / ring.length, lon: sumLon / ring.length };
  }

  if (geometry.type === 'MultiPolygon' && Array.isArray(geometry.coordinates?.[0]?.[0])) {
    const ring = geometry.coordinates[0][0];
    if (!ring.length) return null;
    const [sumLon, sumLat] = ring.reduce(
      (acc: [number, number], coord: [number, number]) => [acc[0] + Number(coord[0]), acc[1] + Number(coord[1])],
      [0, 0]
    );
    return { lat: sumLat / ring.length, lon: sumLon / ring.length };
  }

  return null;
};

// Map controller to smoothly fly to selected city while keeping the entire grid intact
const MapFocusHandler = ({ selectedCityCenter }: { selectedCityCenter?: { lat: number; lon: number } | null }) => {
  const map = useMap();

  useEffect(() => {
    if (!selectedCityCenter) return;
    const lat = Number(selectedCityCenter.lat);
    const lon = Number(selectedCityCenter.lon);
    if (!Number.isFinite(lat) || !Number.isFinite(lon)) return;

    map.flyTo([lat, lon], 8, {
      animate: true,
      duration: 1.2,
    });
  }, [map, selectedCityCenter]);

  return null;
};

const ResetViewControl = () => {
  const map = useMap();
  const defaultCenter: [number, number] = [22.9734, 78.6569];

  return (
    <div className="leaflet-top leaflet-right" style={{ marginTop: '12px', marginRight: '12px' }}>
      <div className="leaflet-control leaflet-bar shadow-xl" style={{ background: '#090d16', border: '1px solid rgba(255,255,255,0.15)', borderRadius: '12px', overflow: 'hidden' }}>
        <button
          type="button"
          onClick={() => map.flyTo(defaultCenter, 5, { animate: true, duration: 1 })}
          style={{
            minWidth: 96,
            height: 34,
            padding: '0 12px',
            color: '#38bdf8',
            fontWeight: 800,
            fontSize: 11,
            background: 'transparent',
            border: 'none',
            cursor: 'pointer',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            gap: '6px',
            letterSpacing: '0.08em',
            textTransform: 'uppercase',
          }}
          title="Reset map view to India"
          aria-label="Reset map view to India"
        >
          <span>↺</span> India View
        </button>
      </div>
    </div>
  );
};

export default function SpatialLeafletMap({
  geoJsonData,
  filter,
  selectedCityName,
  selectedCityCenter,
  cities,
  onSelectCity,
}: SpatialLeafletMapProps) {
  const [stateBoundaries, setStateBoundaries] = useState<any | null>(null);

  useEffect(() => {
    let isMounted = true;

    const loadStateBoundaries = async () => {
      try {
        const response = await fetch('/vaayu_ml/india_states.geojson', { cache: 'no-store' });
        if (!response.ok) return;
        const data = await response.json();
        if (isMounted) setStateBoundaries(data);
      } catch (error) {
        console.error('Failed to load India state boundaries:', error);
      }
    };

    loadStateBoundaries();

    return () => {
      isMounted = false;
    };
  }, []);

  // Map 22 canonical CPCB monitoring cities
  const displayCities = useMemo(() => {
    const rawList = Array.isArray(cities) && cities.length > 0 ? cities : CANONICAL_CITIES;
    return rawList.map((entry: any) => {
      const cityName = entry.city || entry.canonical_city;
      const canonical = CANONICAL_CITIES.find(c => c.city.toLowerCase() === (cityName || '').toLowerCase());
      return {
        city: cityName,
        state: canonical?.state || CITY_TO_STATE[cityName] || 'India',
        lat: Number(entry.lat ?? entry.latitude ?? canonical?.lat),
        lon: Number(entry.lon ?? entry.longitude ?? canonical?.lon),
        pm25_predicted: entry.pm25_predicted ?? entry.predicted_pm25 ?? canonical?.pm25_predicted,
        pm25_observed: entry.pm25_observed ?? entry.observed_pm25 ?? canonical?.pm25_observed,
      };
    }).filter(c => Number.isFinite(c.lat) && Number.isFinite(c.lon));
  }, [cities]);

  const selectedState = useMemo(() => {
    if (!selectedCityName) return null;
    return CITY_TO_STATE[selectedCityName] || null;
  }, [selectedCityName]);

  // CRITICAL RULE: DO NOT FILTER OUT THE D5 GRID WHEN SELECTING A CITY!
  // All 1,095 valid India land prediction cells remain visible at all times.
  const filteredGridFeatures = useMemo(() => {
    const sourceFeatures = Array.isArray(geoJsonData?.features) ? geoJsonData.features : [];
    const resolutionDeg = Number(geoJsonData?.metadata?.resolution_deg ?? 0.5);
    const halfCell = Math.max(0.05, resolutionDeg / 2);

    return sourceFeatures
      .map((feature: any) => {
        if (feature?.geometry?.type === 'Point') {
          return pointToCellPolygonFeature(feature, halfCell);
        }
        return feature;
      })
      .filter((feature: any) => {
        if (!feature) return false;
        const pm25 = Number(feature?.properties?.pm25 ?? 0);
        if (!Number.isFinite(pm25)) return false;
        return matchesFilter(pm25, filter);
      });
  }, [geoJsonData, filter]);

  const defaultCenter: [number, number] = [22.9734, 78.6569];

  return (
    <div className="relative w-full h-[520px] sm:h-[580px] lg:h-[620px] rounded-3xl overflow-hidden border border-white/10 bg-[#020617] shadow-2xl">
      {/* Compact Informative Scientific Header Badge */}
      <div className="absolute bottom-5 left-5 z-[500] max-w-[270px] rounded-2xl bg-slate-950/90 backdrop-blur-md border border-white/10 p-3 shadow-2xl text-slate-200 pointer-events-auto select-none">
        <div className="flex items-center gap-2 mb-1">
          <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse shadow-[0_0_8px_rgba(52,211,153,0.6)]" />
          <h4 className="text-xs font-black uppercase tracking-wider text-white">Spatial PM₂.₅ Estimation</h4>
        </div>
        <p className="text-[10px] text-blue-300 font-bold mb-1.5">LightGBM · ERA5 Meteorology · India</p>
        <div className="grid grid-cols-2 gap-1.5 mb-1.5 text-[9px]">
          <div className="bg-white/5 px-2 py-1 rounded-lg border border-white/5">
            <span className="text-slate-400 block">Resolution:</span>
            <span className="font-bold text-cyan-300">0.50° (~55 km)</span>
          </div>
          <div className="bg-white/5 px-2 py-1 rounded-lg border border-white/5">
            <span className="text-slate-400 block">Grid Cells:</span>
            <span className="font-bold text-emerald-400">1,095 Active</span>
          </div>
        </div>
        <div className="pt-1.5 border-t border-white/10 flex items-center justify-between text-[9px]">
          <span className="text-slate-400">Snapshot:</span>
          <b className="text-slate-200">15 Nov 2024 · 12:00 IST</b>
        </div>
        {selectedCityName && (
          <div className="mt-1.5 pt-1.5 border-t border-white/10 text-[9px] text-cyan-300 flex items-center justify-between">
            <span>Focused: <b>{selectedCityName}</b></span>
            {selectedState && <span className="text-slate-400">({selectedState})</span>}
          </div>
        )}
      </div>

      <MapContainer
        center={defaultCenter}
        zoom={5}
        minZoom={4}
        maxZoom={12}
        style={{ height: '100%', width: '100%' }}
        scrollWheelZoom
        preferCanvas
      >
        {/* Reliable Public OpenStreetMap Basemap — No API Key Required */}
        <TileLayer
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener noreferrer">OpenStreetMap</a> contributors'
          url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
          maxZoom={18}
          opacity={0.88}
        />

        {/* Indian State Boundaries Geographic Reference Layer */}
        {stateBoundaries && (
          <GeoJSON
            key={`states-${selectedState || 'none'}`}
            data={stateBoundaries}
            style={(feature: any) => {
              const stateName = feature?.properties?.state_name;
              const isSelected = selectedState && stateName && 
                (stateName.toLowerCase() === selectedState.toLowerCase() ||
                 stateName.toLowerCase().includes(selectedState.toLowerCase()) ||
                 selectedState.toLowerCase().includes(stateName.toLowerCase()));

              return {
                color: isSelected ? '#06b6d4' : '#64748b',
                weight: isSelected ? 2.5 : 0.8,
                opacity: isSelected ? 0.95 : 0.5,
                fillColor: isSelected ? '#0891b2' : 'transparent',
                fillOpacity: isSelected ? 0.12 : 0,
                dashArray: isSelected ? undefined : '3, 4',
              };
            }}
            onEachFeature={(feature: any, layer) => {
              const stateName = feature?.properties?.state_name || 'State';
              layer.bindTooltip(
                `<div style="font-family: Inter, sans-serif; font-weight: 700; font-size: 11px; color: #0f172a;">${stateName}</div>`,
                { sticky: true, opacity: 0.9 }
              );
            }}
          />
        )}

        {/* D5 Scientific Continuous Spatial PM2.5 Prediction Grid (1,095 cells) */}
        <GeoJSON
          key={`d5-grid-${filter}-${filteredGridFeatures.length}`}
          data={{
            type: 'FeatureCollection',
            features: filteredGridFeatures,
          } as any}
          style={(feature: any) => {
            const pm25 = Number(feature?.properties?.pm25 ?? 0);
            return {
              color: '#0f172a',
              weight: 0.4,
              opacity: 0.6,
              fillColor: getColor(pm25),
              fillOpacity: 0.55,
            };
          }}
          onEachFeature={(feature: any, layer) => {
            const pm25 = Number(feature?.properties?.pm25 ?? 0);
            const category = getCategory(pm25);
            const coords = getRepresentativeCoordinates(feature);
            const coordText = coords ? `${coords.lat.toFixed(2)}°N, ${coords.lon.toFixed(2)}°E` : 'N/A';

            const supportFlag = feature?.properties?.support_flag || 'SUPPORTED';
            const supportColor = supportFlag === 'SUPPORTED' ? '#10b981' : (supportFlag === 'CAUTION' ? '#f59e0b' : '#ef4444');

            layer.bindTooltip(
              `<div style="font-family: Inter, sans-serif; min-width: 175px; padding: 4px;">
                <div style="font-weight: 800; font-size: 13px; margin-bottom: 4px; color: #0f172a;">
                  PM₂.₅ Estimate: ${pm25.toFixed(1)} &micro;g/m&sup3;
                </div>
                <div style="font-size: 12px; color: #334155; margin-bottom: 2px;">
                  <b>Category:</b> ${category}
                </div>
                <div style="font-size: 11px; color: #64748b; margin-bottom: 2px;">
                  <b>Grid Location:</b> ${coordText}
                </div>
                <div style="font-size: 11px; color: #64748b; margin-bottom: 2px;">
                  <b>Resolution:</b> 0.50&deg; &times; 0.50&deg; (~55 km)
                </div>
                <div style="font-size: 11px; font-weight: 700; color: ${supportColor}; text-transform: uppercase;">
                  <b>Spatial Support:</b> ${supportFlag}
                </div>
              </div>`,
              { sticky: true, direction: 'top', opacity: 0.96 }
            );

            layer.on({
              mouseover: () => {
                if ('setStyle' in layer) {
                  (layer as any).setStyle({ weight: 1.5, fillOpacity: 0.85, color: '#ffffff' });
                }
              },
              mouseout: () => {
                if ('setStyle' in layer) {
                  (layer as any).setStyle({ weight: 0.4, fillOpacity: 0.55, color: '#0f172a' });
                }
              },
            });
          }}
        />

        {/* 22 Canonical CPCB Monitoring Cities Geographic Markers */}
        {displayCities.map((city) => {
          const isSelected = selectedCityName && city.city.toLowerCase() === selectedCityName.toLowerCase();
          return (
            <CircleMarker
              key={city.city}
              center={[city.lat, city.lon]}
              radius={isSelected ? 9 : 5.5}
              pathOptions={{
                color: isSelected ? '#38bdf8' : '#0f172a',
                weight: isSelected ? 3.5 : 1.5,
                fillColor: isSelected ? '#0284c7' : '#ffffff',
                fillOpacity: 0.95,
              }}
              eventHandlers={{
                click: () => {
                  onSelectCity?.(city.city);
                },
              }}
            >
              <Tooltip direction="top" offset={[0, -8]} opacity={0.96}>
                <div style={{ fontFamily: 'Inter, sans-serif', padding: '2px', minWidth: '150px' }}>
                  <div style={{ fontWeight: 800, fontSize: '13px', color: '#0f172a' }}>
                    {city.city} <span style={{ fontSize: '11px', color: '#64748b', fontWeight: 600 }}>({city.state})</span>
                  </div>
                  <div style={{ fontSize: '10px', color: '#3b82f6', fontWeight: 700, margin: '2px 0' }}>
                    CPCB CAAQMS Station
                  </div>
                  {city.pm25_predicted != null && (
                    <div style={{ fontSize: '11px', color: '#334155' }}>
                      <b>D5 Estimate:</b> {Number(city.pm25_predicted).toFixed(1)} &micro;g/m&sup3;
                    </div>
                  )}
                  {city.pm25_observed != null && !Number.isNaN(city.pm25_observed) && (
                    <div style={{ fontSize: '11px', color: '#059669' }}>
                      <b>CPCB Ground-Truth:</b> {Number(city.pm25_observed).toFixed(1)} &micro;g/m&sup3;
                    </div>
                  )}
                  <div style={{ fontSize: '9px', color: '#94a3b8', marginTop: '2px' }}>
                    Click to focus map on {city.city}
                  </div>
                </div>
              </Tooltip>
            </CircleMarker>
          );
        })}

        {/* Map Center & Pan Controller */}
        <MapFocusHandler selectedCityCenter={selectedCityCenter} />
        <ResetViewControl />
      </MapContainer>

      {filteredGridFeatures.length === 0 && (
        <div className="absolute inset-0 z-[500] flex items-center justify-center bg-slate-950/70 backdrop-blur-sm text-slate-200 text-sm font-bold">
          No prediction cells match the selected AQI category filter.
        </div>
      )}
    </div>
  );
}
