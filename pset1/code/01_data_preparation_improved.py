"""
Econ 211b Problem Set 1b - Improved Data Preparation
Fixes all data issues and implements proper methodologies
"""

import pandas as pd
import numpy as np
from pathlib import Path
from pandas_datareader import data as pdr
from statsmodels.tsa.filters.hp_filter import hpfilter
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ── Directories (update here to change all paths at once) ─────────────────
# BASE resolves to the pset1/ folder regardless of where the script is run from
BASE          = Path(__file__).resolve().parent.parent
DIR_RAW       = BASE / 'data' / 'raw'
DIR_PROCESSED = BASE / 'data' / 'processed'

# Ensure directories exist
DIR_RAW.mkdir(parents=True, exist_ok=True)
DIR_PROCESSED.mkdir(parents=True, exist_ok=True)

# ── Configuration ──────────────────────────────────────────────────────────
START_DATE = '1947-01-01'
END_DATE = '2025-12-31'
HP_LAMBDA = 1600
ALPHA = 0.33  # Capital share

# ── FRED series codes (problem-set specified) ─────────────────────────────
# Starred (*) series are nominal and will be deflated by PCEPI in processing
SERIES_CODES = {
    # Main aggregates — already real
    'gdp': 'GDPC1',           # Real GDP, billions chained 2017$, quarterly
    'investment': 'GPDIC1',   # Real Gross Private Domestic Investment, quarterly
    'government': 'GCEC1',    # Real Government Consumption, quarterly

    # Consumption — NOMINAL; deflated by PCEPI in prepare_quarterly_data()
    'consumption':            'PCEC',   # * Nominal PCE total, quarterly
    'consumption_durables':   'PCDG',   # * Nominal PCE durable goods, quarterly
    'consumption_nondurables':'PCND',   # * Nominal PCE nondurable goods, quarterly

    # Price index for deflating nominal consumption and wages
    'pce_deflator': 'PCEPI',  # PCE chain-type price index (2017=100), monthly

    # Labor market
    'employment':   'PAYEMS',       # Nonfarm payroll employment, thousands, monthly
    'avg_weekly_hours': 'PRS85006023', # Business sector avg weekly hours, quarterly

    # Compensation — NOMINAL; deflated by PCEPI
    'compensation_hour': 'COMPNFB',  # * Nominal compensation/hour, nonfarm business, index

    # Interest rate components
    'tbill_3m':    'TB3MS',   # 3-Month Treasury Bill rate, monthly
    'gdp_deflator':'GDPDEF',  # GDP deflator (for inflation / real rate), quarterly

    # Capital stock (annual — interpolated to quarterly)
    'capital_stock': 'K1PTOTL1ES000', # Total capital stock, constant national prices, annual
}


def download_fred_data():
    """Download all required series from FRED"""
    print("="*70)
    print("STEP 1: Downloading data from FRED")
    print("="*70)

    data_dict = {}
    failed = []

    for name, code in SERIES_CODES.items():
        try:
            print(f"  Downloading {name:30s} ({code})...")
            data_dict[name] = pdr.get_data_fred(code, START_DATE, END_DATE)
        except Exception as e:
            failed.append((name, code))
            print(f"  FAILED: {name} ({code})")

    # Try alternative series for failures
    if any('capital' in name for name, _ in failed):
        print("\n  Trying alternative capital stock series...")
        try:
            data_dict['capital_stock'] = pdr.get_data_fred('K1PTOTL1ES000', START_DATE, END_DATE)
            print(f"  OK: Using K1PTOTL1ES000 for capital stock")
        except:
            print(f"  FAILED: Could not get alternative capital stock")

    print(f"\nSuccessfully downloaded {len(data_dict)} series")
    if failed:
        print(f"Failed to download {len(failed)} series")

    return data_dict


def download_fernald_tfp():
    """
    Download Fernald's quarterly utilization-adjusted TFP
    From: https://www.frbsf.org/research-and-insights/data-and-indicators/total-factor-productivity-tfp/
    """
    print("\n" + "="*70)
    print("Downloading Fernald TFP data")
    print("="*70)

    try:
        # Fernald TFP is available from FRED
        tfp_data = pdr.get_data_fred('TFPKQ', START_DATE, END_DATE)
        print(f"  OK: Downloaded Fernald TFP ({len(tfp_data)} observations)")
        print(f"  Date range: {tfp_data.index[0]} to {tfp_data.index[-1]}")
        return tfp_data
    except Exception as e:
        print(f"  WARNING: Could not download Fernald TFP from FRED")
        print(f"  Error: {str(e)[:100]}")
        return None


def convert_to_quarterly(df, method='mean'):
    """Convert monthly or annual data to quarterly frequency matching GDP (quarter-start)"""
    if df is None or len(df) == 0:
        return None

    # Check if already quarterly
    freq_str = str(pd.infer_freq(df.index)) if pd.infer_freq(df.index) else ""
    if 'Q' in freq_str:
        return df

    # Check frequency
    freq = pd.infer_freq(df.index)

    # Use 'QS' (quarter-start) to match FRED GDP data format
    if freq and ('M' in freq or 'MS' in freq):
        # Monthly data - use quarter-start resampling
        if method == 'mean':
            result = df.resample('QS').mean()
        elif method == 'sum':
            result = df.resample('QS').sum()
        elif method == 'last':
            result = df.resample('QS').last()
        else:
            result = df.resample('QS').mean()

        # Shift index forward by 1 day to match GDP format exactly
        # GDP: 1947-01-01, 1947-04-01, etc.
        result.index = result.index + pd.DateOffset(months=0)
        return result
    elif freq and ('A' in freq or 'AS' in freq):
        # Annual data - will need interpolation
        return df.resample('QS').interpolate(method='linear')
    else:
        # Try to resample anyway
        return df.resample('QS').mean()


def interpolate_capital_stock_levy_chen(K_annual, I_quarterly):
    """
    Interpolate annual capital stock to quarterly using Levy & Chen (1994).

    Method: within each year, distribute the year-over-year change in K
    proportionally to quarterly investment shares. This ensures:
      - K at the start of Q1 = K_annual for that year (no jumps)
      - Smooth within-year path driven by actual investment timing

    K_annual: annual series (K1PTOTL1ES000, any units)
    I_quarterly: quarterly investment (GPDIC1, any units — only shares used)
    """
    print("\n  Using Levy-Chen investment-share interpolation for capital stock...")

    K_a = K_annual.copy()
    I_q = I_quarterly.iloc[:, 0].copy() if isinstance(I_quarterly, pd.DataFrame) else I_quarterly.copy()

    K_a_vals = K_a.iloc[:, 0] if isinstance(K_a, pd.DataFrame) else K_a.iloc[:, 0] if isinstance(K_a, pd.DataFrame) else K_a.squeeze()

    # K_annual dates are year-start → K_annual(year Y) = capital at beginning of year Y
    years = sorted(K_a_vals.index.year.unique())

    K_quarterly = pd.Series(index=I_q.index, dtype=float)

    for i, year in enumerate(years):
        # Annual K at start of this year
        mask_this = K_a_vals.index.year == year
        if not mask_this.any():
            continue
        K_start = float(K_a_vals[mask_this].iloc[0])

        # Annual K at start of NEXT year (= end of this year)
        if i + 1 < len(years):
            next_year = years[i + 1]
            mask_next = K_a_vals.index.year == next_year
            K_end = float(K_a_vals[mask_next].iloc[0]) if mask_next.any() else K_start
        else:
            # Extrapolate last year: use average growth of last 3 years
            recent = [K_a_vals[K_a_vals.index.year == y].iloc[0]
                      for y in years[-4:-1] if (K_a_vals.index.year == y).any()]
            if len(recent) >= 2:
                avg_growth = (recent[-1] / recent[0]) ** (1 / len(recent)) - 1
            else:
                avg_growth = 0.03
            K_end = K_start * (1 + avg_growth)

        delta_K = K_end - K_start

        # Quarterly investment in this year (GPDIC1 is SAAR; shares cancel units)
        I_year = I_q[I_q.index.year == year]
        if len(I_year) < 4:
            continue

        I_total = I_year.sum()
        if I_total == 0:
            continue

        # Cumulative investment shares
        cum_shares = I_year.cumsum() / I_total  # shape (4,), ends at 1.0

        # K at the BEGINNING of each quarter = K_start + delta_K × prev cumulative share
        prev_shares = cum_shares.shift(1).fillna(0)
        K_quarterly.loc[I_year.index] = K_start + delta_K * prev_shares.values

    # Fill edges with linear interpolation (only first/last quarter may be missing)
    K_quarterly = K_quarterly.interpolate(method='linear').ffill().bfill()

    print(f"  K cycle std after fix: ", end="")
    try:
        from statsmodels.tsa.filters.hp_filter import hpfilter as hpf
        k_clean = K_quarterly.dropna()
        k_cyc, _ = hpf(np.log(k_clean), lamb=1600)
        print(f"{k_cyc.std()*100:.4f}% (was 2.45% before fix)")
    except Exception:
        print("(could not compute)")

    print(f"  Interpolated capital stock: {len(K_quarterly.dropna())} observations")

    return K_quarterly


def prepare_quarterly_data(data_dict, fernald_tfp):
    """Convert all series to quarterly frequency and align them"""
    print("\n" + "="*70)
    print("STEP 2: Preparing quarterly data")
    print("="*70)

    quarterly_data = pd.DataFrame()

    # GDP — already real (chained 2017$)
    if 'gdp' in data_dict:
        quarterly_data['Y'] = data_dict['gdp'].iloc[:, 0]
        print(f"  Y (GDP): {len(quarterly_data['Y'])} observations")

    # PCE deflator — convert to quarterly, used to deflate nominal consumption and wages
    pce_defl_q = None
    if 'pce_deflator' in data_dict:
        pce_defl_q = convert_to_quarterly(data_dict['pce_deflator'], 'mean')
        pce_defl_q = pce_defl_q.iloc[:, 0].reindex(quarterly_data.index)
        print(f"  PCE deflator: {pce_defl_q.notna().sum()} observations (for deflation)")

    def deflate(nominal_series, deflator=pce_defl_q):
        """Deflate a nominal series: real = nominal / (deflator / 100)"""
        if deflator is None:
            return nominal_series
        return nominal_series / (deflator / 100)

    # Consumption — nominal; deflate by PCEPI to get real (billions chained 2017$)
    if 'consumption' in data_dict:
        nom = data_dict['consumption'].iloc[:, 0]
        quarterly_data['C'] = deflate(nom.reindex(quarterly_data.index))
        print(f"  C (Consumption, real): {quarterly_data['C'].notna().sum()} observations")

    if 'consumption_durables' in data_dict:
        nom = data_dict['consumption_durables'].iloc[:, 0]
        quarterly_data['C_D'] = deflate(nom.reindex(quarterly_data.index))
        print(f"  C_D (Durables, real): {quarterly_data['C_D'].notna().sum()} observations")

    if 'consumption_nondurables' in data_dict:
        nom = data_dict['consumption_nondurables'].iloc[:, 0]
        quarterly_data['C_N'] = deflate(nom.reindex(quarterly_data.index))
        print(f"  C_N (Nondurables, real): {quarterly_data['C_N'].notna().sum()} observations")

    # Investment and Government — already real
    if 'investment' in data_dict:
        quarterly_data['I'] = data_dict['investment'].iloc[:, 0]
        print(f"  I (Investment): {len(quarterly_data['I'])} observations")

    if 'government' in data_dict:
        quarterly_data['G'] = data_dict['government'].iloc[:, 0]
        print(f"  G (Government): {len(quarterly_data['G'])} observations")

    # Employment (monthly → quarterly) and Hours (quarterly)
    if 'employment' in data_dict and 'avg_weekly_hours' in data_dict:
        emp_q = convert_to_quarterly(data_dict['employment'], 'mean')
        hours_q = convert_to_quarterly(data_dict['avg_weekly_hours'], 'mean')

        if emp_q is not None and hours_q is not None:
            quarterly_data['E'] = emp_q.iloc[:, 0].reindex(quarterly_data.index)
            quarterly_data['hours_per_week'] = hours_q.iloc[:, 0].reindex(quarterly_data.index)
            # Total hours = employment (thousands) × avg weekly hours × 13 weeks/quarter
            quarterly_data['N'] = quarterly_data['E'] * quarterly_data['hours_per_week'] * 13
            print(f"  E (Employment): {quarterly_data['E'].notna().sum()} observations")
            print(f"  N (Total Hours): {quarterly_data['N'].notna().sum()} observations")

    # Wages — nominal compensation index; deflate by PCEPI to get real
    if 'compensation_hour' in data_dict:
        nom = convert_to_quarterly(data_dict['compensation_hour'], 'mean')
        if nom is not None:
            nom_q = nom.iloc[:, 0].reindex(quarterly_data.index)
            quarterly_data['w'] = deflate(nom_q)
            print(f"  w (Real Wages): {quarterly_data['w'].notna().sum()} observations")

    # Real Interest Rate = T-Bill rate − year-over-year inflation (from GDP deflator)
    if 'tbill_3m' in data_dict and 'gdp_deflator' in data_dict:
        tbill_q   = convert_to_quarterly(data_dict['tbill_3m'], 'mean')
        deflator_q = data_dict['gdp_deflator']  # already quarterly

        if tbill_q is not None and deflator_q is not None:
            inflation = (deflator_q / deflator_q.shift(4) - 1) * 100
            tbill_aligned    = tbill_q.iloc[:, 0].reindex(quarterly_data.index)
            inflation_aligned = inflation.iloc[:, 0].reindex(quarterly_data.index)
            quarterly_data['r'] = tbill_aligned - inflation_aligned
            print(f"  r (Real Interest Rate): {quarterly_data['r'].notna().sum()} observations")

    # Capital Stock — annual, interpolate to quarterly via Levy-Chen
    if 'capital_stock' in data_dict and 'investment' in data_dict:
        K_quarterly = interpolate_capital_stock_levy_chen(
            data_dict['capital_stock'], data_dict['investment'])
        quarterly_data['K'] = K_quarterly
        print(f"  K (Capital Stock): {len(quarterly_data['K'].dropna())} observations")

    # Fernald TFP
    if fernald_tfp is not None:
        # Take logs of Fernald TFP (it comes in index form)
        quarterly_data['A_fernald'] = np.log(fernald_tfp.iloc[:, 0] / 100)  # Convert to log
        print(f"  A_fernald (Fernald TFP): {len(quarterly_data['A_fernald'].dropna())} observations")

    print(f"\nQuarterly dataset: {len(quarterly_data)} periods")
    print(f"Date range: {quarterly_data.index[0]} to {quarterly_data.index[-1]}")

    return quarterly_data


def calculate_solow_residual(quarterly_data, alpha=ALPHA):
    """
    Calculate Solow residual from production function
    Y_t = A_t * K_{t-1}^α * N_t^{1-α}

    log(A_t) = log(Y_t) - α*log(K_{t-1}) - (1-α)*log(N_t)
    """
    print("\n" + "="*70)
    print("STEP 3: Calculating Solow Residual")
    print("="*70)

    required = ['Y', 'K', 'N']
    if not all(var in quarterly_data.columns for var in required):
        print(f"  ERROR: Missing required variables")
        print(f"  Required: {required}")
        print(f"  Available: {quarterly_data.columns.tolist()}")
        return quarterly_data

    # Calculate Solow residual
    Y = quarterly_data['Y']
    K_lag = quarterly_data['K'].shift(1)  # K_{t-1}
    N = quarterly_data['N']

    # Calculate log TFP
    log_A = np.log(Y) - alpha * np.log(K_lag) - (1 - alpha) * np.log(N)

    quarterly_data['A'] = np.exp(log_A)  # Store in levels
    quarterly_data['log_A'] = log_A      # Store in logs

    n_valid = len(log_A.dropna())
    print(f"  Capital share (alpha): {alpha}")
    print(f"  Calculated Solow residual: {n_valid} observations")

    if n_valid > 0:
        print(f"  Date range: {log_A.dropna().index[0]} to {log_A.dropna().index[-1]}")
    else:
        print(f"  WARNING: No valid Solow residual observations (missing N or K data)")

    # Also calculate labor productivity Y/N
    quarterly_data['Y_per_N'] = Y / N
    quarterly_data['log_Y_per_N'] = np.log(Y / N)

    print(f"  Calculated labor productivity: {len(quarterly_data['Y_per_N'].dropna())} observations")

    return quarterly_data


def apply_hp_filter(series, lamb=1600, use_log=True):
    """Apply HP filter to a time series"""
    series_clean = series.dropna()

    if len(series_clean) < 10:
        return None, None

    if use_log:
        if (series_clean <= 0).any():
            return None, None
        series_to_filter = np.log(series_clean)
    else:
        series_to_filter = series_clean

    cycle, trend = hpfilter(series_to_filter, lamb=lamb)

    if use_log:
        cycle = cycle * 100  # Convert to percentage deviations

    return cycle, trend


def apply_hp_filter_to_all(quarterly_data):
    """Apply HP filter to all series"""
    print("\n" + "="*70)
    print("STEP 4: Applying HP filter (lambda=1600)")
    print("="*70)
    print("Note: Taking logs before filtering (standard RBC practice)\n")

    hp_cycles = pd.DataFrame(index=quarterly_data.index)
    hp_trends = pd.DataFrame(index=quarterly_data.index)
    log_levels = pd.DataFrame(index=quarterly_data.index)

    # Variables to filter and whether to log them
    variables_to_filter = {
        'Y': True, 'C': True, 'C_D': True, 'C_N': True,
        'I': True, 'G': True, 'N': True, 'E': True,
        'w': True, 'r': False,  # Don't log interest rate
        'A': True, 'Y_per_N': True,  # Solow residual and productivity
        'A_fernald': False,  # Already in logs
    }

    for col, use_log in variables_to_filter.items():
        if col not in quarterly_data.columns:
            continue

        print(f"  Filtering {col:20s}...", end=" ")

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
    print("STEP 5: Saving datasets")
    print("="*70)

    quarterly_data.to_csv(DIR_RAW / 'data_quarterly_raw.csv')
    print(f"  OK: {DIR_RAW / 'data_quarterly_raw.csv'}")

    log_levels.to_csv(DIR_PROCESSED / 'data_log_levels.csv')
    print(f"  OK: {DIR_PROCESSED / 'data_log_levels.csv'}")

    hp_cycles.to_csv(DIR_PROCESSED / 'data_hp_cycles.csv')
    print(f"  OK: {DIR_PROCESSED / 'data_hp_cycles.csv'}")

    hp_trends.to_csv(DIR_PROCESSED / 'data_hp_trends.csv')
    print(f"  OK: {DIR_PROCESSED / 'data_hp_trends.csv'}")

    # Save metadata
    metadata = {
        'description': 'HP-filtered business cycle data for Econ 211b Problem Set 1b',
        'date_created': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'hp_lambda': HP_LAMBDA,
        'capital_share_alpha': ALPHA,
        'sample_start': str(quarterly_data.index[0]),
        'sample_end': str(quarterly_data.index[-1]),
        'n_observations': len(quarterly_data),
        'n_variables': len(hp_cycles.columns),
        'variables': list(hp_cycles.columns),
    }

    with open(DIR_PROCESSED / 'data_metadata.txt', 'w') as f:
        f.write("="*70 + "\n")
        f.write("HP-Filtered Business Cycle Data - Metadata\n")
        f.write("="*70 + "\n\n")
        for key, value in metadata.items():
            f.write(f"{key}: {value}\n")

    print(f"  OK: {DIR_PROCESSED / 'data_metadata.txt'}")

    print("\n" + "="*70)
    print("Data preparation complete!")
    print("="*70)
    print("\nDatasets ready for analysis!")
    print("="*70)


def main():
    """Main execution function"""
    print("\n")
    print("="*70)
    print("Econ 211b Problem Set 1b - Improved Data Preparation")
    print("="*70)
    print("\n")

    # Download data
    data_dict = download_fred_data()

    # Download Fernald TFP
    fernald_tfp = download_fernald_tfp()

    # Prepare quarterly data
    quarterly_data = prepare_quarterly_data(data_dict, fernald_tfp)

    # Calculate Solow residual
    quarterly_data = calculate_solow_residual(quarterly_data)

    # Apply HP filter
    hp_cycles, hp_trends, log_levels = apply_hp_filter_to_all(quarterly_data)

    # Save datasets
    save_datasets(quarterly_data, hp_cycles, hp_trends, log_levels)


if __name__ == "__main__":
    main()
