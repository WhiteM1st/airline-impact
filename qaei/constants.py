"""Physical constants and fixed assumptions used throughout the assessment."""

# Earth and atmosphere
R_EARTH = 6.371e6        # mean radius, m
A_EARTH = 5.1e14         # surface area, m2
G0 = 9.81                # m/s2
R_GAS = 8.314            # J/mol/K
M_AIR = 28.97e-3         # kg/mol
R_AIR = R_GAS / M_AIR    # J/kg/K
GAMMA = 1.4
CP_AIR = 1004.0          # J/kg/K
EPSILON = 0.622          # M_H2O / M_air

# International Standard Atmosphere
T_SL = 288.15            # K
P_SL = 101325.0          # Pa
LAPSE = 6.5e-3           # K/m
H_TROP = 11000.0         # m

# Jet A-1
LHV = 43.2e6             # J/kg
EI_CO2 = 3.16            # kg/kg
EI_H2O = 1.24            # kg/kg
FSC = 600e-6             # fuel sulphur content, kg S per kg fuel
S_TO_SO2 = 0.98          # fraction of sulphur emitted as SO2

# Molar masses, kg/mol
M_O3 = 48.0e-3
M_NO2 = 46.0e-3

# Landing and take-off cycle: time in mode (s) for idle, approach, climb-out, take-off
LTO_TIMES = (26 * 60.0, 4 * 60.0, 2.2 * 60.0, 0.7 * 60.0)

# Operations
PAX_MASS = 100.0         # kg per passenger including baggage
FLIGHTS_PER_YEAR = 2 * 365
SECONDS_PER_YEAR = 365.25 * 24 * 3600

# Climate metrics
GWP100_NOX = 34.7        # kg CO2e per kg NOx (NO2 mass basis), Lee et al. (2021)
AGWP100_CO2 = 8.8e-14    # yr W m-2 per kg CO2
CONTRAIL_ERF_RF = 0.42   # ratio of effective to instantaneous contrail forcing

# Health impact functions
WORLD_POPULATION = 8.2e9
FRACTION_OVER_30 = 0.65
MORTALITY_ALL_CAUSE_30 = 0.007      # deaths per person per year, ages 30+
MORTALITY_RESPIRATORY = 490e-6      # deaths per person per year
RR_PM25_PER_UGM3 = 1.01             # all-cause, per 1 ug/m3 annual PM2.5
RR_O3_PER_10PPB = 1.14              # respiratory, per 10 ppbv ozone

# Valuation, USD (2024)
VSL_USD = 17.1e6         # value of a statistical life
SCC_USD = 226.0          # social cost of carbon per tonne CO2
