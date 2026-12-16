"""
VAAYU Test Suite - Feature Engineering Validation

Tests the AOD proxy calculation and feature transformations.
"""

import pytest
import numpy as np
from pathlib import Path
import sys

# Add backend to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'backend' / 'training'))

from feature_engineering import (
    compute_aod_proxy,
    compute_ventilation_index,
    compute_inversion_risk,
    compute_washout_flag,
    compute_dew_point_depression,
    compute_distance_from_igp,
    get_geographic_zone,
)


class TestAODProxy:
    """Test AOD proxy calculation (Equation 1 from paper)."""
    
    def test_aod_proxy_basic(self):
        """Test basic AOD proxy calculation"""
        aod = compute_aod_proxy(visibility_km=10.0, humidity_pct=50.0, cloud_cover_pct=30.0)
        assert 0.02 <= aod <= 2.0, f"AOD out of plausible range: {aod}"
    
    def test_aod_proxy_high_visibility(self):
        """High visibility should give low AOD"""
        aod_high_vis = compute_aod_proxy(visibility_km=50.0, humidity_pct=50.0, cloud_cover_pct=10.0)
        aod_low_vis = compute_aod_proxy(visibility_km=1.0, humidity_pct=50.0, cloud_cover_pct=10.0)
        
        assert aod_high_vis < aod_low_vis, "High visibility should give lower AOD"
    
    def test_aod_proxy_high_humidity(self):
        """High humidity should increase AOD (hygroscopic growth)"""
        aod_dry = compute_aod_proxy(visibility_km=10.0, humidity_pct=20.0, cloud_cover_pct=10.0)
        aod_wet = compute_aod_proxy(visibility_km=10.0, humidity_pct=90.0, cloud_cover_pct=10.0)
        
        assert aod_wet > aod_dry, "High humidity should increase AOD"
    
    def test_aod_proxy_cloud_cover(self):
        """Cloud cover should affect AOD via contamination factor"""
        aod_clear = compute_aod_proxy(visibility_km=10.0, humidity_pct=50.0, cloud_cover_pct=0.0)
        aod_cloudy = compute_aod_proxy(visibility_km=10.0, humidity_pct=50.0, cloud_cover_pct=100.0)
        
        assert aod_cloudy > aod_clear, "Cloud cover should increase AOD"
    
    def test_aod_proxy_clipping(self):
        """AOD should be clipped to [0.02, 2.0]"""
        # Test lower bound
        aod_low = compute_aod_proxy(visibility_km=50.0, humidity_pct=0.0, cloud_cover_pct=0.0)
        assert aod_low >= 0.02, f"AOD should be >= 0.02, got {aod_low}"
        
        # Test upper bound
        aod_high = compute_aod_proxy(visibility_km=0.1, humidity_pct=100.0, cloud_cover_pct=100.0)
        assert aod_high <= 2.0, f"AOD should be <= 2.0, got {aod_high}"
    
    def test_aod_proxy_consistency(self):
        """AOD proxy should be deterministic"""
        aod1 = compute_aod_proxy(10.0, 50.0, 30.0)
        aod2 = compute_aod_proxy(10.0, 50.0, 30.0)
        assert aod1 == aod2, "AOD proxy should be deterministic"


class TestVentilationIndex:
    """Test ventilation index calculation."""
    
    def test_ventilation_positive(self):
        """Ventilation index should be positive"""
        vent = compute_ventilation_index(wind_speed_kmh=5.0, pressure_hpa=1000.0)
        assert vent > 0, "Ventilation index should be positive"
    
    def test_ventilation_increases_with_wind(self):
        """Ventilation should increase with wind speed"""
        vent_low = compute_ventilation_index(wind_speed_kmh=1.0, pressure_hpa=1000.0)
        vent_high = compute_ventilation_index(wind_speed_kmh=10.0, pressure_hpa=1000.0)
        
        assert vent_high > vent_low, "Higher wind speed should increase ventilation"
    
    def test_ventilation_clipping(self):
        """Ventilation should be clipped to [0.01, 100]"""
        vent = compute_ventilation_index(wind_speed_kmh=0.1, pressure_hpa=1000.0)
        assert vent >= 0.01, "Ventilation should be >= 0.01"


class TestInversionRisk:
    """Test temperature inversion risk flag."""
    
    def test_inversion_risk_cold_and_calm(self):
        """Risk flag should be 1 when T<15°C AND wind<3 km/h"""
        risk = compute_inversion_risk(temp_c=10.0, wind_speed_kmh=2.0)
        assert risk == 1, "Should detect inversion risk"
    
    def test_inversion_risk_warm(self):
        """Risk flag should be 0 when T>=15°C"""
        risk = compute_inversion_risk(temp_c=20.0, wind_speed_kmh=2.0)
        assert risk == 0, "No inversion risk in warm conditions"
    
    def test_inversion_risk_windy(self):
        """Risk flag should be 0 when wind>=3 km/h"""
        risk = compute_inversion_risk(temp_c=10.0, wind_speed_kmh=5.0)
        assert risk == 0, "No inversion risk with high wind"
    
    def test_inversion_risk_is_binary(self):
        """Risk flag should be 0 or 1"""
        for temp in [5.0, 10.0, 15.0, 20.0]:
            for wind in [1.0, 3.0, 5.0, 10.0]:
                risk = compute_inversion_risk(temp_c=temp, wind_speed_kmh=wind)
                assert risk in [0, 1], f"Risk should be binary, got {risk}"


class TestWashoutFlag:
    """Test precipitation washout flag."""
    
    def test_washout_dry(self):
        """Flag should be 0 for precip <= 5 mm"""
        flag = compute_washout_flag(precip_mm=3.0)
        assert flag == 0, "No washout for light rain"
    
    def test_washout_heavy_rain(self):
        """Flag should be 1 for precip > 5 mm"""
        flag = compute_washout_flag(precip_mm=10.0)
        assert flag == 1, "Washout for heavy rain"
    
    def test_washout_boundary(self):
        """Test boundary at 5 mm"""
        flag_low = compute_washout_flag(precip_mm=4.9)
        flag_high = compute_washout_flag(precip_mm=5.1)
        
        assert flag_low == 0
        assert flag_high == 1


class TestDewPointDepression:
    """Test dew point depression calculation."""
    
    def test_dew_depression_positive(self):
        """Dew depression should be non-negative"""
        dew_depr = compute_dew_point_depression(temp_c=25.0, humidity_pct=50.0)
        assert dew_depr >= 0, "Dew depression should be non-negative"
    
    def test_dew_depression_high_humidity(self):
        """Low dew depression when humidity is high"""
        dew_dry = compute_dew_point_depression(temp_c=25.0, humidity_pct=30.0)
        dew_wet = compute_dew_point_depression(temp_c=25.0, humidity_pct=90.0)
        
        assert dew_dry > dew_wet, "Higher humidity should lower dew depression"
    
    def test_dew_depression_saturation(self):
        """Dew depression should be ~0 at saturation"""
        dew_depr = compute_dew_point_depression(temp_c=25.0, humidity_pct=100.0)
        assert dew_depr == 0.0, "Dew depression should be 0 at saturation"


class TestGeographicDistance:
    """Test distance from IGP center calculation."""
    
    def test_igp_distance_at_center(self):
        """Distance at IGP center (26.5, 81.0) should be ~0"""
        dist = compute_distance_from_igp(lat=26.5, lon=81.0)
        assert dist < 0.01, f"Distance at IGP center should be ~0, got {dist}"
    
    def test_igp_distance_positive(self):
        """Distance should be positive"""
        dist = compute_distance_from_igp(lat=10.0, lon=75.0)
        assert dist > 0, "Distance should be positive"
    
    def test_igp_distance_consistency(self):
        """Distance should be symmetric"""
        dist1 = compute_distance_from_igp(lat=30.0, lon=81.0)
        dist2 = compute_distance_from_igp(lat=23.0, lon=81.0)
        
        # Both 3.5° away from 26.5°N
        assert abs(dist1 - dist2) < 0.1, "Symmetric distances should be similar"


class TestGeographicZone:
    """Test geographic zone encoding."""
    
    def test_zone_igp_north(self):
        """Zone 0 for IGP (North)"""
        zone = get_geographic_zone(lat=28.0, lon=80.0)
        assert zone == 0, "Should be zone 0 (North) for IGP"
    
    def test_zone_south(self):
        """Zone 1 for South"""
        zone = get_geographic_zone(lat=12.0, lon=80.0)
        assert zone == 1, "Should be zone 1 (South)"
    
    def test_zone_west(self):
        """Zone 2 for West"""
        zone = get_geographic_zone(lat=20.0, lon=72.0)
        assert zone == 2, "Should be zone 2 (West)"
    
    def test_zone_east(self):
        """Zone 3 for East"""
        zone = get_geographic_zone(lat=20.0, lon=90.0)
        assert zone == 3, "Should be zone 3 (East)"
    
    def test_zone_valid_range(self):
        """All zones should be in [0, 4]"""
        for lat in range(8, 38):
            for lon in range(68, 98, 5):
                zone = get_geographic_zone(lat=float(lat), lon=float(lon))
                assert 0 <= zone <= 4, f"Zone out of range: {zone}"


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])
