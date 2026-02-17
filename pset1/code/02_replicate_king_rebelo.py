"""
Econ 211b Problem Set 1b - Replicate King & Rebelo Figures and Tables
Produces figures and tables using cleaned HP-filtered data
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.filters.hp_filter import hpfilter
import warnings
warnings.filterwarnings('ignore')

# Set matplotlib style for publication-quality figures
plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['axes.titlesize'] = 11
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9

# Configuration
ALPHA = 0.33  # Capital share in production function


def load_data():
    """Load preprocessed data from CSV files"""
    print("="*70)
    print("Loading preprocessed data...")
    print("="*70)

    try:
        raw_data = pd.read_csv('data_quarterly_raw.csv', index_col=0, parse_dates=True)
        log_levels = pd.read_csv('data_log_levels.csv', index_col=0, parse_dates=True)
        hp_cycles = pd.read_csv('data_hp_cycles.csv', index_col=0, parse_dates=True)
        hp_trends = pd.read_csv('data_hp_trends.csv', index_col=0, parse_dates=True)

        print(f"  OK: Loaded raw data: {raw_data.shape}")
        print(f"  OK: Loaded log levels: {log_levels.shape}")
        print(f"  OK: Loaded HP cycles: {hp_cycles.shape}")
        print(f"  OK: Loaded HP trends: {hp_trends.shape}")
        print(f"  Date range: {raw_data.index[0]} to {raw_data.index[-1]}\n")

        return raw_data, log_levels, hp_cycles, hp_trends

    except FileNotFoundError as e:
        print(f"\nERROR: Could not find data files!")
        print(f"Please run 01_data_preparation.py first.\n")
        raise e


def calculate_solow_residual(raw_data, alpha=ALPHA):
    """
    Calculate Solow residual (TFP) from production function:
    Y_t = A_t * K_{t-1}^α * N_t^{1-α}

    Taking logs:
    log(A_t) = log(Y_t) - α*log(K_{t-1}) - (1-α)*log(N_t)
    """
    print("="*70)
    print("Calculating Solow Residual (TFP)")
    print("="*70)

    if 'Y' not in raw_data or 'N' not in raw_data or 'K' not in raw_data:
        print("  WARNING: Missing required data for Solow residual")
        print(f"  Available columns: {raw_data.columns.tolist()}")
        return None

    # Get the data
    Y = raw_data['Y']
    N = raw_data['N']
    K = raw_data['K'].shift(1)  # K_{t-1}

    # Calculate log TFP
    log_A = np.log(Y) - alpha * np.log(K) - (1 - alpha) * np.log(N)
    log_A = log_A.dropna()

    print(f"  Capital share (alpha): {alpha}")
    print(f"  Calculated TFP for {len(log_A)} observations")

    if len(log_A) == 0:
        print(f"  WARNING: No valid TFP observations")
        return None, None, None

    print(f"  Date range: {log_A.index[0]} to {log_A.index[-1]}")

    # Apply HP filter to log TFP
    if len(log_A) > 10:
        cycle, trend = hpfilter(log_A, lamb=1600)
        cycle_pct = cycle * 100  # Convert to percentage deviations

        print(f"  OK: Applied HP filter to TFP\n")
        return log_A, trend, cycle_pct
    else:
        print(f"  WARNING: Insufficient data for HP filter\n")
        return log_A, None, None


def calculate_labor_productivity(raw_data):
    """Calculate labor productivity Y/N"""
    if 'Y' in raw_data.columns and 'N' in raw_data.columns:
        Y_N = raw_data['Y'] / raw_data['N']
        log_Y_N = np.log(Y_N)

        # Apply HP filter
        if len(log_Y_N.dropna()) > 10:
            cycle, trend = hpfilter(log_Y_N.dropna(), lamb=1600)
            cycle_pct = cycle * 100

            return log_Y_N, trend, cycle_pct
        else:
            return log_Y_N, None, None
    else:
        return None, None, None


def create_figure1_panel_a(log_levels, hp_trends):
    """
    Replicate Figure 1, Panel A: Output and HP Trend
    Shows log output and HP trend
    """
    print("="*70)
    print("Creating Figure 1, Panel A: Output and HP Trend")
    print("="*70)

    fig, ax = plt.subplots(figsize=(10, 6))

    if 'Y' in log_levels.columns and 'Y' in hp_trends.columns:
        # Plot log output
        ax.plot(log_levels.index, log_levels['Y'], 'b-', linewidth=1.5,
                label='Log Output', alpha=0.7)

        # Plot HP trend
        ax.plot(hp_trends.index, hp_trends['Y'], 'r-', linewidth=2,
                label='HP Trend')

        ax.set_xlabel('Date')
        ax.set_ylabel('Logarithm')
        ax.set_title('Figure 1, Panel A: Output and HP Trend', fontweight='bold', pad=15)
        ax.legend(loc='upper left', frameon=True, shadow=True)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('figure1_panel_a_output_and_trend.png', dpi=300, bbox_inches='tight')
        print("  OK: Saved: figure1_panel_a_output_and_trend.png\n")
        plt.close()
    else:
        print("  ERROR: Missing output data\n")


def create_figure2(hp_cycles):
    """
    Replicate Figure 2: Cyclical Components of Output, Investment, and Consumption
    """
    print("="*70)
    print("Creating Figure 2: Output, Investment, Consumption (Cyclical)")
    print("="*70)

    fig, axes = plt.subplots(3, 1, figsize=(10, 10))

    # Panel A: Output
    if 'Y' in hp_cycles.columns:
        axes[0].plot(hp_cycles.index, hp_cycles['Y'], 'b-', linewidth=1.5)
        axes[0].axhline(y=0, color='k', linestyle='-', linewidth=0.8, alpha=0.5)
        axes[0].set_ylabel('Percent')
        axes[0].set_title('Output', fontweight='bold')
        axes[0].grid(True, alpha=0.3)

    # Panel B: Investment
    if 'I' in hp_cycles.columns:
        axes[1].plot(hp_cycles.index, hp_cycles['I'], 'r-', linewidth=1.5)
        axes[1].axhline(y=0, color='k', linestyle='-', linewidth=0.8, alpha=0.5)
        axes[1].set_ylabel('Percent')
        axes[1].set_title('Investment', fontweight='bold')
        axes[1].grid(True, alpha=0.3)

    # Panel C: Consumption
    if 'C' in hp_cycles.columns:
        axes[2].plot(hp_cycles.index, hp_cycles['C'], 'g-', linewidth=1.5)
        axes[2].axhline(y=0, color='k', linestyle='-', linewidth=0.8, alpha=0.5)
        axes[2].set_ylabel('Percent')
        axes[2].set_xlabel('Date')
        axes[2].set_title('Consumption', fontweight='bold')
        axes[2].grid(True, alpha=0.3)

    plt.suptitle('Figure 2: Cyclical Components - Output, Investment, Consumption',
                 fontweight='bold', fontsize=12, y=0.995)
    plt.tight_layout()
    plt.savefig('figure2_output_investment_consumption.png', dpi=300, bbox_inches='tight')
    print("  OK: Saved: figure2_output_investment_consumption.png\n")
    plt.close()


def create_figure3(hp_cycles, raw_data):
    """
    Replicate Figure 3: Cyclical Components of Hours and Productivity
    """
    print("="*70)
    print("Creating Figure 3: Hours and Productivity (Cyclical)")
    print("="*70)

    # Calculate productivity if needed
    log_Y_N, trend_Y_N, cycle_Y_N = calculate_labor_productivity(raw_data)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    # Panel A: Hours
    if 'N' in hp_cycles.columns:
        axes[0].plot(hp_cycles.index, hp_cycles['N'], 'b-', linewidth=1.5)
        axes[0].axhline(y=0, color='k', linestyle='-', linewidth=0.8, alpha=0.5)
        axes[0].set_ylabel('Percent')
        axes[0].set_title('Hours', fontweight='bold')
        axes[0].grid(True, alpha=0.3)
    else:
        axes[0].text(0.5, 0.5, 'Hours data not available',
                     ha='center', va='center', transform=axes[0].transAxes)

    # Panel B: Productivity (Y/N)
    if cycle_Y_N is not None:
        axes[1].plot(cycle_Y_N.index, cycle_Y_N, 'g-', linewidth=1.5)
        axes[1].axhline(y=0, color='k', linestyle='-', linewidth=0.8, alpha=0.5)
        axes[1].set_ylabel('Percent')
        axes[1].set_xlabel('Date')
        axes[1].set_title('Productivity (Output per Hour)', fontweight='bold')
        axes[1].grid(True, alpha=0.3)
    else:
        axes[1].text(0.5, 0.5, 'Productivity data not available',
                     ha='center', va='center', transform=axes[1].transAxes)

    plt.suptitle('Figure 3: Cyclical Components - Hours and Productivity',
                 fontweight='bold', fontsize=12, y=0.995)
    plt.tight_layout()
    plt.savefig('figure3_hours_productivity.png', dpi=300, bbox_inches='tight')
    print("  OK: Saved: figure3_hours_productivity.png\n")
    plt.close()


def create_figure4(hp_cycles):
    """
    Replicate Figure 4: Cyclical Components of Wages and Interest Rate
    """
    print("="*70)
    print("Creating Figure 4: Wages and Real Interest Rate (Cyclical)")
    print("="*70)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    # Panel A: Real Wages
    if 'w' in hp_cycles.columns:
        axes[0].plot(hp_cycles.index, hp_cycles['w'], 'r-', linewidth=1.5)
        axes[0].axhline(y=0, color='k', linestyle='-', linewidth=0.8, alpha=0.5)
        axes[0].set_ylabel('Percent')
        axes[0].set_title('Real Wages', fontweight='bold')
        axes[0].grid(True, alpha=0.3)
    else:
        axes[0].text(0.5, 0.5, 'Wage data not available',
                     ha='center', va='center', transform=axes[0].transAxes)

    # Panel B: Real Interest Rate
    if 'r' in hp_cycles.columns:
        axes[1].plot(hp_cycles.index, hp_cycles['r'], 'b-', linewidth=1.5)
        axes[1].axhline(y=0, color='k', linestyle='-', linewidth=0.8, alpha=0.5)
        axes[1].set_ylabel('Percent')
        axes[1].set_xlabel('Date')
        axes[1].set_title('Real Interest Rate', fontweight='bold')
        axes[1].grid(True, alpha=0.3)
    else:
        axes[1].text(0.5, 0.5, 'Interest rate data not available',
                     ha='center', va='center', transform=axes[1].transAxes)

    plt.suptitle('Figure 4: Cyclical Components - Wages and Interest Rate',
                 fontweight='bold', fontsize=12, y=0.995)
    plt.tight_layout()
    plt.savefig('figure4_wages_interest_rate.png', dpi=300, bbox_inches='tight')
    print("  OK: Saved: figure4_wages_interest_rate.png\n")
    plt.close()


def create_table1(hp_cycles, raw_data):
    """
    Replicate Table 1: Business Cycle Statistics
    """
    print("="*70)
    print("Creating Table 1: Business Cycle Statistics")
    print("="*70)

    # Calculate additional variables if needed
    log_Y_N, trend_Y_N, cycle_Y_N = calculate_labor_productivity(raw_data)
    log_A, trend_A, cycle_A = calculate_solow_residual(raw_data)

    # Combine all cyclical components
    all_cycles = hp_cycles.copy()

    if cycle_Y_N is not None:
        all_cycles['Y/N'] = cycle_Y_N

    if cycle_A is not None:
        all_cycles['A'] = cycle_A

    # Define variable order and names (following King-Rebelo Table 1)
    variable_order = ['Y', 'C', 'I', 'N', 'Y/N', 'w', 'r', 'A']
    variable_names = {
        'Y': 'Output',
        'C': 'Consumption',
        'I': 'Investment',
        'N': 'Hours',
        'Y/N': 'Productivity',
        'w': 'Real Wage',
        'r': 'Real Interest Rate',
        'A': 'Solow Residual'
    }

    # Calculate statistics
    stats_rows = []

    # Get output std for relative calculations
    if 'Y' in all_cycles.columns:
        y_std = all_cycles['Y'].std()
    else:
        y_std = 1.0

    for var in variable_order:
        if var not in all_cycles.columns:
            continue

        series = all_cycles[var].dropna()

        if len(series) < 2:
            continue

        # Calculate statistics
        std_dev = series.std()
        rel_std = std_dev / y_std if y_std > 0 else np.nan

        if 'Y' in all_cycles.columns:
            # Correlation with output
            corr_y = series.corr(all_cycles['Y'])
            # Cross-correlation at different lags
            corr_lag1 = series.corr(all_cycles['Y'].shift(-1))
            corr_lag2 = series.corr(all_cycles['Y'].shift(-2))
        else:
            corr_y = corr_lag1 = corr_lag2 = np.nan

        # Autocorrelation
        autocorr = series.autocorr(lag=1)

        stats_rows.append({
            'Variable': variable_names.get(var, var),
            'Std Dev (%)': std_dev,
            'Relative Std Dev': rel_std,
            'Corr(x,Y)': corr_y,
            'Autocorr': autocorr,
        })

    # Create DataFrame
    stats_df = pd.DataFrame(stats_rows)

    # Display table
    print("\n" + "="*70)
    print("Table 1: Business Cycle Statistics (HP-filtered data, 1947-2025)")
    print("="*70)
    print(stats_df.to_string(index=False, float_format='%.2f'))
    print("="*70 + "\n")

    # Save to CSV
    stats_df.to_csv('table1_business_cycle_statistics.csv', index=False, float_format='%.4f')
    print("  OK: Saved: table1_business_cycle_statistics.csv")

    # Save formatted version
    with open('table1_business_cycle_statistics.txt', 'w') as f:
        f.write("="*70 + "\n")
        f.write("Table 1: Business Cycle Statistics (HP-filtered data)\n")
        f.write("Replication of King & Rebelo (1999) with modern data\n")
        f.write("="*70 + "\n\n")
        f.write(stats_df.to_string(index=False, float_format='%.2f'))
        f.write("\n\n" + "="*70 + "\n")
        f.write("Notes:\n")
        f.write("- All variables (except real interest rate) are logged before HP filtering\n")
        f.write("- HP filter parameter lambda = 1600 (standard for quarterly data)\n")
        f.write("- Cyclical components expressed as percentage deviations from trend\n")
        f.write("- Std Dev (%) is the standard deviation of the cyclical component\n")
        f.write("- Relative Std Dev is std dev relative to output\n")
        f.write("- Corr(x,Y) is correlation with output\n")
        f.write("- Autocorr is first-order autocorrelation\n")
        f.write("="*70 + "\n")

    print("  OK: Saved: table1_business_cycle_statistics.txt\n")

    return stats_df


def create_comparison_table(stats_df):
    """Create a comparison table with King-Rebelo results"""
    print("="*70)
    print("Creating Comparison with King-Rebelo (1999)")
    print("="*70)

    # King-Rebelo Table 1 results (1954:1-1991:2)
    kr_results = {
        'Output': {'std': 1.81, 'rel_std': 1.00, 'corr_y': 1.00, 'autocorr': 0.84},
        'Consumption': {'std': 1.35, 'rel_std': 0.75, 'corr_y': 0.87, 'autocorr': 0.80},
        'Investment': {'std': 5.30, 'rel_std': 2.93, 'corr_y': 0.92, 'autocorr': 0.87},
        'Hours': {'std': 1.79, 'rel_std': 0.99, 'corr_y': 0.88, 'autocorr': 0.88},
        'Productivity': {'std': 1.02, 'rel_std': 0.56, 'corr_y': 0.72, 'autocorr': 0.69},
        'Real Wage': {'std': 0.68, 'rel_std': 0.38, 'corr_y': 0.17, 'autocorr': 0.66},
        'Real Interest Rate': {'std': 0.30, 'rel_std': 0.17, 'corr_y': 0.22, 'autocorr': 0.57},
        'Solow Residual': {'std': 0.98, 'rel_std': 0.54, 'corr_y': 0.87, 'autocorr': 0.68},
    }

    comparison_rows = []

    for _, row in stats_df.iterrows():
        var_name = row['Variable']
        if var_name in kr_results:
            kr = kr_results[var_name]
            comparison_rows.append({
                'Variable': var_name,
                'Our Std Dev': row['Std Dev (%)'],
                'K-R Std Dev': kr['std'],
                'Our Corr(Y)': row['Corr(x,Y)'],
                'K-R Corr(Y)': kr['corr_y'],
                'Our Autocorr': row['Autocorr'],
                'K-R Autocorr': kr['autocorr'],
            })

    comparison_df = pd.DataFrame(comparison_rows)

    print("\n" + "="*90)
    print("Comparison: Our Results (1947-2025) vs. King-Rebelo (1954-1991)")
    print("="*90)
    print(comparison_df.to_string(index=False, float_format='%.2f'))
    print("="*90 + "\n")

    # Save comparison
    comparison_df.to_csv('table1_comparison_with_king_rebelo.csv', index=False, float_format='%.4f')
    print("  OK: Saved: table1_comparison_with_king_rebelo.csv\n")

    return comparison_df


def main():
    """Main execution function"""
    print("\n")
    print("="*70)
    print("Econ 211b Problem Set 1b - Replicate King & Rebelo")
    print("="*70)
    print("\n")

    # Load preprocessed data
    raw_data, log_levels, hp_cycles, hp_trends = load_data()

    # Create figures
    create_figure1_panel_a(log_levels, hp_trends)
    create_figure2(hp_cycles)
    create_figure3(hp_cycles, raw_data)
    create_figure4(hp_cycles)

    # Create tables
    stats_df = create_table1(hp_cycles, raw_data)
    comparison_df = create_comparison_table(stats_df)

    print("\n" + "="*70)
    print("All figures and tables generated successfully!")
    print("="*70)
    print("\nGenerated files:")
    print("  Figures:")
    print("    - figure1_panel_a_output_and_trend.png")
    print("    - figure2_output_investment_consumption.png")
    print("    - figure3_hours_productivity.png")
    print("    - figure4_wages_interest_rate.png")
    print("\n  Tables:")
    print("    - table1_business_cycle_statistics.csv")
    print("    - table1_business_cycle_statistics.txt")
    print("    - table1_comparison_with_king_rebelo.csv")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
