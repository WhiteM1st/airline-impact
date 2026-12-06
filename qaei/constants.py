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

# LTO mode durations (s) in idle, approach, climb-out and take-off order.
LTO_TIMES = (26 * 60.0, 4 * 60.0, 2.2 * 60.0, 0.7 * 60.0)

# Operations
PAX_MASS = 100.0         # kg per passenger including baggage
FLIGHTS_PER_YEAR = 2 * 365
SECONDS_PER_YEAR = 365.25 * 24 * 3600

# Annual route NOx perturbation in the GEOS-Chem runs (kg as NO2).
NOX_REFERENCE = 28.1e6

# Climate metrics
GWP100_NOX = 34.7        # kg CO2e per kg NOx (NO2 mass basis), Lee et al. (2021)
AGWP100_CO2 = 8.8e-14    # yr W m-2 per kg CO2
CONTRAIL_ERF_RF = 0.42   # ratio of effective to instantaneous contrail forcing
GWP100_SO2 = -226.0      # kg CO2e per kg SO2, aerosol-radiation, Lee et al. (2021) Table 5
GWP100_SOOT = 1166.0     # kg CO2e per kg soot, aerosol-radiation, Lee et al. (2021) Table 5

# Health impact functions
WORLD_POPULATION = 8.2e9
FRACTION_OVER_30 = 0.65
MORTALITY_ALL_CAUSE_30 = 0.007      # deaths per person per year, ages 30+
MORTALITY_RESPIRATORY = 490e-6      # deaths per person per year
RR_PM25_PER_UGM3 = 1.01             # all-cause, per 1 ug/m3 annual PM2.5
RR_O3_PER_10PPB = 1.14              # respiratory, per 10 ppbv ozone

# Sulphate PM2.5 deaths per kg of SO2 not emitted. Kapadia et al. (2016) find
# ~620 deaths/yr avoided (95% CI 230-1020) when the whole fleet goes from 600
# to 15 ppm sulphur; their year-2000 inventory has 0.236 Tg SO2, so the
# change is 0.236e9 * (585/600) kg SO2.
DEATHS_PER_KG_SO2 = 620.0 / (0.236e9 * 585.0 / 600.0)

# Valuation, USD (2024). Tutorial 4 updates the US EPA 2006 VSL for real US
# GDP per capita (income elasticity 0.7) and the GDP deflator. The figures are
# FRED's annual means of A939RX0Q048SBEA and annual A191RD3A086NBEA.
VSL_USD = 7.4e6 * (68788.5 / 54993.5) ** 0.7 * (125.587 / 84.071)
SCC_USD = 226.0          # EPA 2020 emissions, 2% discount rate, USD2024/t CO2
GBP_PER_USD = 1.0 / 1.278    # 2024 average exchange rate

# IATA gives an average jet fuel price of USD 99 per barrel for 2024.
BARREL = 0.158987        # m3
JET_DENSITY = 800.0      # kg/m3
JET_FUEL_USD_PER_KG = 99.0 / (BARREL * JET_DENSITY)

# SAF scenario from the coursework brief
SAF_NOX_FACTOR = 0.95
SAF_NVPM_FACTOR = 0.50
SAF_FSC = 0.0
SAF_PRICE_FACTOR = 2.0
# Halving the initial ice crystal number cuts contrail cirrus forcing by
# roughly 20% (Burkhardt et al., 2018). Halving soot number gives 15% in
# Bock and Burkhardt (2019).
SAF_CONTRAIL_FACTOR = 0.80
