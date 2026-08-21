"""
Project Relliq: Physical Constants & Specification Parameters
SOAIDEATHON-SH3 / Logothetis (2020) & 4-Modality Multi-Sensor Standards.
"""

# ==============================================================================
# 1. Optical Star Tracker & Narrow-Field Camera Spec (Visible CMOS/CCD)
# ==============================================================================
PIXEL_PITCH_M = 13.0e-6        # 13 µm
FOCAL_LENGTH_M = 2.68          # 2.68 m (2680 mm)
SENSOR_WIDTH_M = 0.026624      # 26.624 mm = 2048 * 13 µm
NATIVE_RESOLUTION = (2048, 2048)
TRAINING_RESOLUTION = (640, 640)
FOV_DEGREES = 0.57             # Narrow FOV telephoto
FRAME_RATE_FPS = 60.0          # 60 FPS tracking
EXPOSURE_TIME_S = 0.02         # 20 ms integration time
COSMIC_RAY_RATE_PER_FRAME = (3, 10)  # Poisson-distributed cosmic ray hits per frame
BLOOMING_THRESHOLD_DN = 245    # Pixel value triggering full-well electron spill

# ==============================================================================
# 2. Thermal Infrared (TIR / LWIR 8–14 µm) Sensor Spec
# ==============================================================================
TIR_BIT_DEPTH = 14             # 14-bit radiometric radiance map (0 - 16383 DN)
TIR_WAVELENGTH_MIN_UM = 8.0
TIR_WAVELENGTH_MAX_UM = 14.0
SPACE_BACKGROUND_TEMP_K = 3.0  # Cosmic microwave background
EARTH_LIMB_TEMP_K = 290.0      # Earth upper atmosphere / surface radiation
THERMAL_STATE_TEMPS = {
    "hot": (350.0, 400.0),     # Direct solar heating
    "cooling": (250.0, 320.0), # Penumbra transition
    "cold": (150.0, 200.0),    # Umbra / deep eclipse
}
FPA_STRIPE_NOISE_STD = 2.5     # Microbolometer column-wise fixed pattern noise

# ==============================================================================
# 3. Spaceborne LiDAR Sensor Spec (Pulsed ToF)
# ==============================================================================
LIDAR_WAVELENGTH_NM = 1064.0   # Nd:YAG laser pulse (1064 nm)
LIDAR_PULSE_ENERGY_J = 0.010   # 10 mJ pulse energy
LIDAR_BEAM_DIV_RAD = 0.0005    # 0.5 mrad divergence
LIDAR_RECEIVER_DIAMETER_M = 0.15 # 15 cm optical aperture
LIDAR_MAX_RANGE_M = 15000.0    # 15 km maximum detection range
LIDAR_RANGE_JITTER_M = 0.03    # 3 cm standard deviation (ToF timing jitter)
LIDAR_SOLAR_NOISE_COUNTS = (5, 25) # Background solar photon dark counts per frame

# Material Reflectivities (at 1064 nm)
REFLECTIVITY_TABLE = {
    "metal": 0.90,             # Polished aluminium / MLI insulation
    "rock": 0.25,              # Chondritic / silicate asteroid fragment
    "solar_panel": 0.08,       # Anti-reflective coated photovoltaic silicon
    "carbon_fiber": 0.04,      # Structural composites
}

# ==============================================================================
# 4. Spaceborne X/K-Band Radar Spec (Pulsed Doppler / FMCW)
# ==============================================================================
RADAR_CARRIER_FREQ_HZ = 10.0e9 # 10.0 GHz (X-Band)
RADAR_WAVELENGTH_M = 0.03      # lambda = c / fc = 0.03 m (3 cm)
RADAR_BANDWIDTH_HZ = 150.0e6   # 150 MHz (Range resolution = c / 2B = 1.0 m)
RADAR_PRF_HZ = 5000.0          # 5 kHz PRF (Unambiguous velocity = +/- 37.5 m/s)
RADAR_RANGE_BINS = 256         # Range axis dimension
RADAR_DOPPLER_BINS = 128       # Velocity axis dimension
RADAR_PEAK_POWER_W = 50.0      # 50 W peak RF power
RADAR_NOISE_FIGURE_DB = 3.5    # Receiver noise figure
RADAR_RANGE_RES_M = 1.0        # Range resolution per bin
RADAR_VEL_RES_MS = 0.58        # Velocity resolution per bin

# ==============================================================================
# 5. Orbital Dynamics Envelope (LEO)
# ==============================================================================
ORBIT_ALTITUDE_MIN_KM = 1500.0
ORBIT_ALTITUDE_MAX_KM = 2000.0
ORBITAL_SPEED_MIN_MS = 6900.0
ORBITAL_SPEED_MAX_MS = 7116.0
SEPARATION_MIN_KM = 0.0
SEPARATION_MAX_KM = 100.0
INCLINATION_MIN_DEG = -45.0
INCLINATION_MAX_DEG = 45.0

DEBRIS_RADIUS_MIN_M = 0.5
DEBRIS_RADIUS_MAX_M = 3.0
SIZE_TO_DISTANCE_RATIO_MIN = 1.0e-5  # Below this, debris is sub-pixel (<1px)
SIZE_TO_DISTANCE_RATIO_MAX = 4.0e-3  # Near-range maximum

# ==============================================================================
# 6. Factor-Grid Matrix Targets
# ==============================================================================
FACTOR_GRID_BUCKETS = {
    "flares": {"none": 400, "low": 400, "med": 400, "high": 400}, # 1600 total
    "thermal": {"hot": 400, "cooling": 400, "cold": 400},         # 1200 total
    "size": {"small": 400, "med": 400, "large": 400},             # 1200 total
    "illumination": {"sunlit": 400, "eclipse": 400},               # 800 total
    "negatives": 500,                                              # 500 zero-object
    "multi_object": 500                                            # 500 multi/occluded
}
TOTAL_MIN_TARGET_FRAMES = 5800
