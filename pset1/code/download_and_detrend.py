"""
Econ 211b Problem Set 1b - Part 1: Updated Business Cycle Facts
Download data from FRED and apply HP filter for detrending
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pandas_datareader import data as pdr
from statsmodels.tsa.filters.hp_filter import hpfilter
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set up date range
start_date = '1947-01-01'
end_date = '2025-12-31'

# FRED series codes as suggested in the problem set
series_codes = {
    'gdp': 'GDPC1',                    # Real GDP
    'consumption': 'PCEC',             # Personal Consumption Expenditures
    'consumption_durables': 'PCDG',    # Durables consumption
    'consumption_nondurables': 'PCND', # Nondurables consumption
    'investment': 'GPDIC1',            # Real Gross Private Domestic Investment
    'government': 'GCEC1',             # Real Government Consumption Expenditures
    'employment': 'PAYEMS',            # Total Nonfarm Payrolls (monthly, will convert)
    'hours': 'PRS85006023',            # Average Weekly Hours (monthly, will convert)
    'wages': 'COMPNFB',                # Real Compensation Per Hour, Nonfarm Business Sector
    'capital_stock': 'K1PTOTL1ES000',  # Capital Stock (annual, will interpolate)
}

# Additional series for real interest rate and labor share calculations
additional_series = {
    'tbill_3m': 'TB3MS',               # 3-Month Treasury Bill
    'cpi': 'CPIAUCSL',                 # CPI for inflation calculation
    'compensation': 'A576RC1',         # Compensation of Employees (annual)
    'national_income': 'A032RC1',      # National Income (annual)
}

def download_fred_data():
    """Download all required series from FRED"""
    print("Downloading data from FRED...")

    data_dict = {}

    # Download main series
    for name, code in series_codes.items():
        try:
            print(f"  Downloading {name} ({code})...")
            data_dict[name] = pdr.get_data_fred(code, start_date, end_date)
        except Exception as e:
            print(f"  Warning: Could not download {name} ({code}): {e}")

    # Download additional series
    for name, code in additional_series.items():
        try:
            print(f"  Downloading {name} ({code})...")
            data_dict[name] = pdr.get_data_fred(code, start_date, end_date)
        except Exception as e:
            print(f"  Warning: Could not download {name} ({code}): {e}")

    return data_dict

def convert_to_quarterly(df, method='mean'):
    """Convert monthly or annual data to quarterly frequency"""
    if df.index.freqstr and 'Q' in df.index.freqstr:
        return df  # Already quarterly

    if method == 'mean':
        return df.resample('Q').mean()
    elif method == 'sum':
        return df.resample('Q').sum()
    elif method == 'last':
        return df.resample('Q').last()
    else:
        return df.resample('Q').mean()

def calculate_real_interest_rate(tbill, cpi):
    """Calculate real interest rate using Fisher equation"""
    # Convert both to quarterly
    tbill_q = convert_to_quarterly(tbill, 'mean')
    cpi_q = convert_to_quarterly(cpi, 'last')

    # Calculate inflation rate (annualized)
    inflation = (cpi_q / cpi_q.shift(4) - 1) * 100

    # Real rate ≈ nominal rate - inflation
    real_rate = tbill_q.iloc[:, 0] - inflation.iloc[:, 0]

    return pd.DataFrame(real_rate, columns=['real_interest_rate'])

def apply_hp_filter(series, lamb=1600, use_log=True):
    """
    Apply HP filter to a time series
    lamb=1600 is standard for quarterly data
    use_log: if True, apply filter to log of series (standard for RBC analysis)
    """
    # Remove NaN values
    series_clean = series.dropna()

    if len(series_clean) < 10:
        print(f"Warning: Series too short for HP filter ({len(series_clean)} observations)")
        return None, None

    # Take logs if requested (standard practice for most variables)
    if use_log:
        # Ensure all values are positive
        if (series_clean <= 0).any():
            print(f"Warning: Series contains non-positive values, cannot take log")
            return None, None
        series_to_filter = np.log(series_clean)
    else:
        series_to_filter = series_clean

    # Apply HP filter
    cycle, trend = hpfilter(series_to_filter, lamb=lamb)

    # Convert cycle to percentage deviations (multiply by 100)
    # This is because log deviations ≈ percentage deviations for small changes
    if use_log:
        cycle = cycle * 100  # Now in percent

    return cycle, trend

def prepare_quarterly_data(data_dict):
    """Convert all series to quarterly frequency and align them"""
    print("\nPreparing quarterly data...")

    quarterly_data = pd.DataFrame()

    # GDP (already quarterly)
    if 'gdp' in data_dict:
        quarterly_data['Y'] = data_dict['gdp'].iloc[:, 0]

    # Consumption (quarterly)
    if 'consumption' in data_dict:
        quarterly_data['C'] = data_dict['consumption'].iloc[:, 0]

    # Durables consumption (quarterly)
    if 'consumption_durables' in data_dict:
        quarterly_data['C_D'] = data_dict['consumption_durables'].iloc[:, 0]

    # Nondurables consumption (quarterly)
    if 'consumption_nondurables' in data_dict:
        quarterly_data['C_N'] = data_dict['consumption_nondurables'].iloc[:, 0]

    # Investment (quarterly)
    if 'investment' in data_dict:
        quarterly_data['I'] = data_dict['investment'].iloc[:, 0]

    # Government (quarterly)
    if 'government' in data_dict:
        quarterly_data['G'] = data_dict['government'].iloc[:, 0]

    # Employment (monthly to quarterly - average)
    if 'employment' in data_dict:
        emp_q = convert_to_quarterly(data_dict['employment'], 'mean')
        quarterly_data['E'] = emp_q.iloc[:, 0]

    # Hours (monthly to quarterly - average)
    if 'hours' in data_dict:
        hours_q = convert_to_quarterly(data_dict['hours'], 'mean')
        quarterly_data['hours'] = hours_q.iloc[:, 0]
        # Total hours = employment * weekly hours
        if 'E' in quarterly_data:
            quarterly_data['N'] = quarterly_data['E'] * quarterly_data['hours']

    # Wages (quarterly)
    if 'wages' in data_dict:
        quarterly_data['w'] = data_dict['wages'].iloc[:, 0]

    # Real interest rate
    if 'tbill_3m' in data_dict and 'cpi' in data_dict:
        real_rate = calculate_real_interest_rate(data_dict['tbill_3m'], data_dict['cpi'])
        quarterly_data['r'] = real_rate

    # Capital stock (annual to quarterly - will interpolate later)
    if 'capital_stock' in data_dict:
        # For now, just resample to quarterly using interpolation
        cap_q = data_dict['capital_stock'].resample('Q').interpolate(method='linear')
        quarterly_data['K'] = cap_q.iloc[:, 0]

    return quarterly_data

def calculate_business_cycle_statistics(data, hp_filtered_data):
    """
    Calculate business cycle statistics similar to King-Rebelo table 1
    - Standard deviations (in percentage points for logged variables)
    - Correlations with output
    - Autocorrelations

    Note: hp_filtered_data should contain percentage deviations from trend
    (i.e., cyclical components from log-filtered data × 100)
    """
    print("\nCalculating business cycle statistics...")

    stats = pd.DataFrame(columns=['Variable', 'Std Dev (%)', 'Relative Std Dev',
                                   'Correlation with Y', 'Autocorrelation'])

    # Use HP-filtered data for cyclical components
    variables = hp_filtered_data.columns

    # Calculate standard deviation of output for relative calculations
    if 'Y' in hp_filtered_data.columns:
        y_std = hp_filtered_data['Y'].std()
    else:
        y_std = 1.0

    for var in variables:
        series = hp_filtered_data[var].dropna()

        if len(series) < 2:
            continue

        std_dev = series.std()
        rel_std = std_dev / y_std if y_std > 0 else np.nan

        if 'Y' in hp_filtered_data.columns:
            corr_y = hp_filtered_data[var].corr(hp_filtered_data['Y'])
        else:
            corr_y = np.nan

        autocorr = series.autocorr(lag=1)

        stats = pd.concat([stats, pd.DataFrame({
            'Variable': [var],
            'Std Dev (%)': [std_dev],
            'Relative Std Dev': [rel_std],
            'Correlation with Y': [corr_y],
            'Autocorrelation': [autocorr]
        })], ignore_index=True)

    return stats

def main():
    """Main execution function"""
    print("="*70)
    print("Econ 211b Problem Set 1b - Part 1: Business Cycle Facts")
    print("="*70)

    # Download data
    data_dict = download_fred_data()

    # Prepare quarterly data
    quarterly_data = prepare_quarterly_data(data_dict)

    # Save raw quarterly data
    quarterly_data.to_csv('data_quarterly_raw.csv')
    print(f"\nRaw quarterly data saved to: data_quarterly_raw.csv")
    print(f"Data range: {quarterly_data.index[0]} to {quarterly_data.index[-1]}")
    print(f"Number of observations: {len(quarterly_data)}")

    # Apply HP filter to each series
    print("\nApplying HP filter (lambda=1600)...")
    print("Note: Taking logs before filtering (standard RBC practice)")
    hp_filtered_data = pd.DataFrame(index=quarterly_data.index)
    hp_trends = pd.DataFrame(index=quarterly_data.index)

    for col in quarterly_data.columns:
        print(f"  Filtering {col}...")
        # Real interest rate should not be logged (it can be negative)
        use_log = (col != 'r')
        cycle, trend = apply_hp_filter(quarterly_data[col], lamb=1600, use_log=use_log)
        if cycle is not None:
            hp_filtered_data[col] = cycle
            hp_trends[col] = trend

    # Save HP-filtered data
    hp_filtered_data.to_csv('data_hp_filtered.csv')
    hp_trends.to_csv('data_hp_trends.csv')
    print(f"\nHP-filtered cyclical components saved to: data_hp_filtered.csv")
    print(f"HP-filtered trends saved to: data_hp_trends.csv")

    # Calculate business cycle statistics
    stats = calculate_business_cycle_statistics(quarterly_data, hp_filtered_data)

    # Display and save statistics
    print("\n" + "="*70)
    print("Business Cycle Statistics (HP-filtered data)")
    print("="*70)
    print(stats.to_string(index=False))

    stats.to_csv('business_cycle_statistics.csv', index=False)
    print(f"\nStatistics saved to: business_cycle_statistics.csv")

    # Create some diagnostic plots
    print("\nCreating diagnostic plots...")
    create_diagnostic_plots(quarterly_data, hp_filtered_data, hp_trends)

    print("\n" + "="*70)
    print("Data download and detrending complete!")
    print("="*70)

def create_diagnostic_plots(raw_data, hp_cycles, hp_trends):
    """Create diagnostic plots for visual inspection"""
    # Plot GDP: raw, trend, and cycle
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))

    # Raw GDP
    axes[0].plot(raw_data.index, raw_data['Y'], 'b-', linewidth=1.5)
    axes[0].set_title('Real GDP (Raw Data)', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Billions of 2012 Dollars')
    axes[0].grid(True, alpha=0.3)

    # HP Trend
    axes[1].plot(hp_trends.index, hp_trends['Y'], 'r-', linewidth=1.5)
    axes[1].set_title('Real GDP (HP Trend)', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Billions of 2012 Dollars')
    axes[1].grid(True, alpha=0.3)

    # HP Cycle
    axes[2].plot(hp_cycles.index, hp_cycles['Y'], 'g-', linewidth=1.5)
    axes[2].axhline(y=0, color='k', linestyle='--', alpha=0.5)
    axes[2].set_title('Real GDP (HP Cyclical Component)', fontsize=12, fontweight='bold')
    axes[2].set_ylabel('Percent Deviation from Trend')
    axes[2].set_xlabel('Date')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('gdp_decomposition.png', dpi=300, bbox_inches='tight')
    print(f"  GDP decomposition plot saved to: gdp_decomposition.png")
    plt.close()

    # Plot cyclical components of key variables
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    if 'C' in hp_cycles:
        axes[0, 0].plot(hp_cycles.index, hp_cycles['C'], linewidth=1.5)
        axes[0, 0].axhline(y=0, color='k', linestyle='--', alpha=0.5)
        axes[0, 0].set_title('Consumption (% Deviation from Trend)', fontweight='bold')
        axes[0, 0].set_ylabel('Percent')
        axes[0, 0].grid(True, alpha=0.3)

    if 'I' in hp_cycles:
        axes[0, 1].plot(hp_cycles.index, hp_cycles['I'], linewidth=1.5, color='orange')
        axes[0, 1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
        axes[0, 1].set_title('Investment (% Deviation from Trend)', fontweight='bold')
        axes[0, 1].set_ylabel('Percent')
        axes[0, 1].grid(True, alpha=0.3)

    if 'N' in hp_cycles:
        axes[1, 0].plot(hp_cycles.index, hp_cycles['N'], linewidth=1.5, color='green')
        axes[1, 0].axhline(y=0, color='k', linestyle='--', alpha=0.5)
        axes[1, 0].set_title('Total Hours (% Deviation from Trend)', fontweight='bold')
        axes[1, 0].set_ylabel('Percent')
        axes[1, 0].grid(True, alpha=0.3)

    if 'w' in hp_cycles:
        axes[1, 1].plot(hp_cycles.index, hp_cycles['w'], linewidth=1.5, color='red')
        axes[1, 1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
        axes[1, 1].set_title('Real Wages (% Deviation from Trend)', fontweight='bold')
        axes[1, 1].set_ylabel('Percent')
        axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('cyclical_components.png', dpi=300, bbox_inches='tight')
    print(f"  Cyclical components plot saved to: cyclical_components.png")
    plt.close()

if __name__ == "__main__":
    main()
