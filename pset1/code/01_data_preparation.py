"""
Econ 211b Problem Set 1b - Data Preparation
Download data from FRED, clean, and apply HP filter
Produces clean datasets ready for analysis
"""

import pandas as pd
import numpy as np
from pandas_datareader import data as pdr
from statsmodels.tsa.filters.hp_filter import hpfilter
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Configuration
START_DATE = '1947-01-01'
END_DATE = '2025-12-31'
HP_LAMBDA = 1600  # Standard for quarterly data

# FRED series codes
SERIES_CODES = {
    'gdp': 'GDPC1',                    # Real GDP
    'consumption': 'PCEC',             # Personal Consumption Expenditures
    'consumption_durables': 'PCDG',    # Durables consumption
    'consumption_nondurables': 'PCND', # Nondurables consumption
    'investment': 'GPDIC1',            # Real Gross Private Domestic Investment
    'government': 'GCEC1',             # Real Government Consumption Expenditures
    'employment': 'PAYEMS',            # Total Nonfarm Payrolls (monthly)
    'hours': 'PRS85006023',            # Average Weekly Hours (monthly)
    'wages': 'COMPNFB',                # Real Compensation Per Hour
    'capital_stock': 'K1PTOTL1ES000',  # Capital Stock (annual)
    'tbill_3m': 'TB3MS',               # 3-Month Treasury Bill
    'cpi': 'CPIAUCSL',                 # CPI for inflation calculation
    'compensation': 'A576RC1',         # Compensation of Employees
}


def download_fred_data():
    """Download all required series from FRED"""
    print("="*70)
    print("STEP 1: Downloading data from FRED")
    print("="*70)

    data_dict = {}

    for name, code in SERIES_CODES.items():
        try:
            print(f"  Downloading {name:25s} ({code})...")
            data_dict[name] = pdr.get_data_fred(code, START_DATE, END_DATE)
        except Exception as e:
            print(f"  WARNING: Could not download {name} ({code})")
            print(f"           {str(e)[:80]}...")

    print(f"\nSuccessfully downloaded {len(data_dict)} series")
    return data_dict


def convert_to_quarterly(df, method='mean'):
    """Convert monthly or annual data to quarterly frequency"""
    if df.index.freqstr and 'Q' in df.index.freqstr:
        return df

    if method == 'mean':
        return df.resample('Q').mean()
    elif method == 'sum':
        return df.resample('Q').sum()
    elif method == 'last':
        return df.resample('Q').last()
    else:
        return df.resample('Q').mean()


def calculate_real_interest_rate(tbill, cpi):
    """Calculate real interest rate using ex-post Fisher equation"""
    tbill_q = convert_to_quarterly(tbill, 'mean')
    cpi_q = convert_to_quarterly(cpi, 'last')

    # Calculate inflation rate (annualized, year-over-year)
    inflation = (cpi_q / cpi_q.shift(4) - 1) * 100

    # Real rate ≈ nominal rate - inflation
    real_rate = tbill_q.iloc[:, 0] - inflation.iloc[:, 0]

    return pd.DataFrame(real_rate, columns=['real_interest_rate'])


def prepare_quarterly_data(data_dict):
    """Convert all series to quarterly frequency and align them"""
    print("\n" + "="*70)
    print("STEP 2: Converting to quarterly frequency")
    print("="*70)

    quarterly_data = pd.DataFrame()

    # GDP (already quarterly)
    if 'gdp' in data_dict:
        quarterly_data['Y'] = data_dict['gdp'].iloc[:, 0]
        print(f"  Y (GDP): {len(quarterly_data['Y'])} observations")

    # Consumption components
    if 'consumption' in data_dict:
        quarterly_data['C'] = data_dict['consumption'].iloc[:, 0]
        print(f"  C (Consumption): {len(quarterly_data['C'])} observations")

    if 'consumption_durables' in data_dict:
        quarterly_data['C_D'] = data_dict['consumption_durables'].iloc[:, 0]
        print(f"  C_D (Durables): {len(quarterly_data['C_D'])} observations")

    if 'consumption_nondurables' in data_dict:
        quarterly_data['C_N'] = data_dict['consumption_nondurables'].iloc[:, 0]
        print(f"  C_N (Nondurables): {len(quarterly_data['C_N'])} observations")

    # Investment
    if 'investment' in data_dict:
        quarterly_data['I'] = data_dict['investment'].iloc[:, 0]
        print(f"  I (Investment): {len(quarterly_data['I'])} observations")

    # Government
    if 'government' in data_dict:
        quarterly_data['G'] = data_dict['government'].iloc[:, 0]
        print(f"  G (Government): {len(quarterly_data['G'])} observations")

    # Employment (monthly to quarterly)
    if 'employment' in data_dict:
        emp_q = convert_to_quarterly(data_dict['employment'], 'mean')
        quarterly_data['E'] = emp_q.iloc[:, 0]
        print(f"  E (Employment): {len(quarterly_data['E'].dropna())} observations")

    # Hours (monthly to quarterly)
    if 'hours' in data_dict:
        hours_q = convert_to_quarterly(data_dict['hours'], 'mean')
        quarterly_data['hours_per_worker'] = hours_q.iloc[:, 0]
        print(f"  hours: {len(quarterly_data['hours_per_worker'].dropna())} observations")

        # Total hours = employment * hours per worker
        if 'E' in quarterly_data:
            quarterly_data['N'] = quarterly_data['E'] * quarterly_data['hours_per_worker']
            print(f"  N (Total Hours): {len(quarterly_data['N'].dropna())} observations")

    # Wages
    if 'wages' in data_dict:
        quarterly_data['w'] = data_dict['wages'].iloc[:, 0]
        print(f"  w (Real Wages): {len(quarterly_data['w'])} observations")

    # Real interest rate
    if 'tbill_3m' in data_dict and 'cpi' in data_dict:
        real_rate = calculate_real_interest_rate(data_dict['tbill_3m'], data_dict['cpi'])
        quarterly_data['r'] = real_rate
        print(f"  r (Real Interest Rate): {len(quarterly_data['r'].dropna())} observations")

    # Capital stock (annual to quarterly via interpolation)
    if 'capital_stock' in data_dict:
        cap_q = data_dict['capital_stock'].resample('Q').interpolate(method='linear')
        quarterly_data['K'] = cap_q.iloc[:, 0]
        print(f"  K (Capital Stock): {len(quarterly_data['K'].dropna())} observations")

    print(f"\nQuarterly dataset: {len(quarterly_data)} periods")
    print(f"Date range: {quarterly_data.index[0]} to {quarterly_data.index[-1]}")

    return quarterly_data


def apply_hp_filter(series, lamb=1600, use_log=True):
    """
    Apply HP filter to a time series

    Parameters:
    -----------
    series : pd.Series
        Time series to filter
    lamb : float
        HP filter smoothing parameter (1600 for quarterly data)
    use_log : bool
        If True, apply filter to log of series (standard for RBC analysis)

    Returns:
    --------
    cycle : pd.Series
        Cyclical component (percentage deviations if use_log=True)
    trend : pd.Series
        Trend component (in logs if use_log=True)
    """
    series_clean = series.dropna()

    if len(series_clean) < 10:
        return None, None

    # Take logs if requested (standard practice for most variables)
    if use_log:
        if (series_clean <= 0).any():
            print(f"    WARNING: Series contains non-positive values, cannot take log")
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


def apply_hp_filter_to_all(quarterly_data):
    """Apply HP filter to all series in the dataset"""
    print("\n" + "="*70)
    print("STEP 3: Applying HP filter (lambda=1600)")
    print("="*70)
    print("Note: Taking logs before filtering (standard RBC practice)")
    print("      Cyclical components expressed as % deviations from trend\n")

    hp_cycles = pd.DataFrame(index=quarterly_data.index)
    hp_trends = pd.DataFrame(index=quarterly_data.index)
    log_levels = pd.DataFrame(index=quarterly_data.index)

    for col in quarterly_data.columns:
        print(f"  Filtering {col:20s}...", end=" ")

        # Real interest rate should not be logged (it can be negative)
        use_log = (col != 'r')

        cycle, trend = apply_hp_filter(quarterly_data[col], lamb=HP_LAMBDA, use_log=use_log)

        if cycle is not None:
            hp_cycles[col] = cycle
            hp_trends[col] = trend
            if use_log:
                log_levels[col] = np.log(quarterly_data[col])
            print("OK")
        else:
            print("SKIP (insufficient data)")

    print(f"\nSuccessfully filtered {len(hp_cycles.columns)} variables")

    return hp_cycles, hp_trends, log_levels


def save_datasets(quarterly_data, hp_cycles, hp_trends, log_levels):
    """Save all datasets to CSV files"""
    print("\n" + "="*70)
    print("STEP 4: Saving datasets")
    print("="*70)

    # Save raw quarterly data
    quarterly_data.to_csv('data_quarterly_raw.csv')
    print(f"  OK: data_quarterly_raw.csv")

    # Save log-transformed data
    log_levels.to_csv('data_log_levels.csv')
    print(f"  OK: data_log_levels.csv")

    # Save HP-filtered cyclical components (% deviations)
    hp_cycles.to_csv('data_hp_cycles.csv')
    print(f"  OK: data_hp_cycles.csv")

    # Save HP-filtered trends (in logs for most variables)
    hp_trends.to_csv('data_hp_trends.csv')
    print(f"  OK: data_hp_trends.csv")

    # Create metadata file
    metadata = {
        'description': 'HP-filtered business cycle data for Econ 211b Problem Set 1b',
        'date_created': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'hp_lambda': HP_LAMBDA,
        'sample_start': str(quarterly_data.index[0]),
        'sample_end': str(quarterly_data.index[-1]),
        'n_observations': len(quarterly_data),
        'n_variables': len(hp_cycles.columns),
        'variables': list(hp_cycles.columns),
    }

    with open('data_metadata.txt', 'w') as f:
        f.write("="*70 + "\n")
        f.write("HP-Filtered Business Cycle Data - Metadata\n")
        f.write("="*70 + "\n\n")
        for key, value in metadata.items():
            f.write(f"{key}: {value}\n")

    print(f"  OK: data_metadata.txt")

    print("\n" + "="*70)
    print("Data preparation complete!")
    print("="*70)
    print("\nFiles created:")
    print("  - data_quarterly_raw.csv : Raw quarterly data (levels)")
    print("  - data_log_levels.csv    : Log-transformed data")
    print("  - data_hp_cycles.csv     : HP cyclical components (% deviations)")
    print("  - data_hp_trends.csv     : HP trend components (logs)")
    print("  - data_metadata.txt      : Dataset metadata")
    print("\nReady for analysis and figure generation!")
    print("="*70)


def main():
    """Main execution function"""
    print("\n")
    print("="*70)
    print("Econ 211b Problem Set 1b - Data Preparation")
    print("="*70)
    print("\n")

    # Download data
    data_dict = download_fred_data()

    # Prepare quarterly data
    quarterly_data = prepare_quarterly_data(data_dict)

    # Apply HP filter to all series
    hp_cycles, hp_trends, log_levels = apply_hp_filter_to_all(quarterly_data)

    # Save all datasets
    save_datasets(quarterly_data, hp_cycles, hp_trends, log_levels)


if __name__ == "__main__":
    main()
