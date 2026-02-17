"""
Econ 211b Problem Set 1b - Create Improved Figures
King & Rebelo style plots with white background and output overlay
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from statsmodels.tsa.filters.hp_filter import hpfilter
import warnings
warnings.filterwarnings('ignore')

# ── Directories (update here to change all paths at once) ─────────────────
# BASE resolves to the pset1/ folder regardless of where the script is run from
BASE          = Path(__file__).resolve().parent.parent
DIR_RAW       = BASE / 'data' / 'raw'
DIR_PROCESSED = BASE / 'data' / 'processed'
DIR_FIGURES   = BASE / 'output' / 'figures'
DIR_TABLES    = BASE / 'output' / 'tables'

# Ensure output directories exist
for d in [DIR_FIGURES, DIR_TABLES]:
    d.mkdir(parents=True, exist_ok=True)

# ── Matplotlib style ───────────────────────────────────────────────────────
plt.style.use('default')  # White background
plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
    'font.size': 14,           # Bigger base font
    'axes.labelsize': 16,      # Bigger axis labels
    'axes.titlesize': 18,      # Bigger titles
    'xtick.labelsize': 13,     # Bigger x-tick labels
    'ytick.labelsize': 13,     # Bigger y-tick labels
    'legend.fontsize': 14,     # Bigger legend
    'figure.titlesize': 20,    # Bigger figure title
    'lines.linewidth': 2.0,    # Thicker lines
})


def load_data():
    """Load preprocessed data"""
    print("="*70)
    print("Loading data...")
    print("="*70)

    raw_data   = pd.read_csv(DIR_RAW       / 'data_quarterly_raw.csv', index_col=0, parse_dates=True)
    log_levels = pd.read_csv(DIR_PROCESSED / 'data_log_levels.csv',    index_col=0, parse_dates=True)
    hp_cycles  = pd.read_csv(DIR_PROCESSED / 'data_hp_cycles.csv',     index_col=0, parse_dates=True)
    hp_trends  = pd.read_csv(DIR_PROCESSED / 'data_hp_trends.csv',     index_col=0, parse_dates=True)

    print(f"  Loaded {hp_cycles.shape[1]} HP-filtered variables")
    print(f"  Date range: {raw_data.index[0]} to {raw_data.index[-1]}\n")

    return raw_data, log_levels, hp_cycles, hp_trends


def create_figure1_panel_a(log_levels, hp_trends):
    """
    Figure 1, Panel A: Output and HP Trend (in logs)
    """
    print("Creating Figure 1, Panel A...")

    fig, ax = plt.subplots(figsize=(12, 7))

    if 'Y' in log_levels.columns and 'Y' in hp_trends.columns:
        ax.plot(log_levels.index, log_levels['Y'], 'b-', linewidth=2,
                label='Log Output', alpha=0.6)
        ax.plot(hp_trends.index, hp_trends['Y'], 'r-', linewidth=2.5,
                label='HP Trend')

        ax.set_xlabel('Date', fontsize=16, fontweight='bold')
        ax.set_ylabel('Logarithm', fontsize=16, fontweight='bold')
        ax.set_title('Figure 1, Panel A: Output and HP Trend',
                     fontsize=20, fontweight='bold', pad=20)
        ax.legend(loc='upper left', frameon=True, shadow=True, fontsize=14)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        plt.tight_layout()
        out = DIR_FIGURES / 'figure1_panel_a_output_and_trend.png'
        plt.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"  Saved: {out}\n")
        plt.close()


def create_figure2_with_output(hp_cycles):
    """
    Figure 2: Output, Investment, Consumption - with Output overlay
    Following King-Rebelo style with output shown in each panel
    """
    print("Creating Figure 2...")

    fig, axes = plt.subplots(3, 1, figsize=(14, 12))

    # Panel A: Output alone
    if 'Y' in hp_cycles.columns:
        axes[0].plot(hp_cycles.index, hp_cycles['Y'], 'b-', linewidth=2.5, label='Output')
        axes[0].axhline(y=0, color='k', linestyle='-', linewidth=0.8, alpha=0.5)
        axes[0].set_ylabel('Percent', fontsize=16, fontweight='bold')
        axes[0].set_title('Output', fontsize=18, fontweight='bold')
        axes[0].legend(fontsize=14, loc='best')
        axes[0].grid(True, alpha=0.3, linestyle='--')
        axes[0].spines['top'].set_visible(False)
        axes[0].spines['right'].set_visible(False)

    # Panel B: Investment + Output
    if 'I' in hp_cycles.columns and 'Y' in hp_cycles.columns:
        axes[1].plot(hp_cycles.index, hp_cycles['I'], 'r-', linewidth=2.5, label='Investment')
        axes[1].plot(hp_cycles.index, hp_cycles['Y'], 'b--', linewidth=2, alpha=0.6, label='Output')
        axes[1].axhline(y=0, color='k', linestyle='-', linewidth=0.8, alpha=0.5)
        axes[1].set_ylabel('Percent', fontsize=16, fontweight='bold')
        axes[1].set_title('Investment', fontsize=18, fontweight='bold')
        axes[1].legend(fontsize=14, loc='best')
        axes[1].grid(True, alpha=0.3, linestyle='--')
        axes[1].spines['top'].set_visible(False)
        axes[1].spines['right'].set_visible(False)

    # Panel C: Consumption + Output
    if 'C' in hp_cycles.columns and 'Y' in hp_cycles.columns:
        axes[2].plot(hp_cycles.index, hp_cycles['C'], 'g-', linewidth=2.5, label='Consumption')
        axes[2].plot(hp_cycles.index, hp_cycles['Y'], 'b--', linewidth=2, alpha=0.6, label='Output')
        axes[2].axhline(y=0, color='k', linestyle='-', linewidth=0.8, alpha=0.5)
        axes[2].set_ylabel('Percent', fontsize=16, fontweight='bold')
        axes[2].set_xlabel('Date', fontsize=16, fontweight='bold')
        axes[2].set_title('Consumption', fontsize=18, fontweight='bold')
        axes[2].legend(fontsize=14, loc='best')
        axes[2].grid(True, alpha=0.3, linestyle='--')
        axes[2].spines['top'].set_visible(False)
        axes[2].spines['right'].set_visible(False)

    plt.suptitle('Figure 2: Cyclical Components - Output, Investment, Consumption',
                 fontsize=20, fontweight='bold', y=0.998)
    plt.tight_layout()
    out = DIR_FIGURES / 'figure2_output_investment_consumption.png'
    plt.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"  Saved: {out}\n")
    plt.close()


def create_figure3_with_output(hp_cycles):
    """
    Figure 3: Hours and Productivity - with Output overlay
    """
    print("Creating Figure 3...")

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    # Panel A: Hours + Output
    if 'N' in hp_cycles.columns and 'Y' in hp_cycles.columns:
        axes[0].plot(hp_cycles.index, hp_cycles['N'], 'purple', linewidth=2.5, label='Hours')
        axes[0].plot(hp_cycles.index, hp_cycles['Y'], 'b--', linewidth=2, alpha=0.6, label='Output')
        axes[0].axhline(y=0, color='k', linestyle='-', linewidth=0.8, alpha=0.5)
        axes[0].set_ylabel('Percent', fontsize=16, fontweight='bold')
        axes[0].set_title('Hours', fontsize=18, fontweight='bold')
        axes[0].legend(fontsize=14, loc='best')
        axes[0].grid(True, alpha=0.3, linestyle='--')
        axes[0].spines['top'].set_visible(False)
        axes[0].spines['right'].set_visible(False)
    else:
        axes[0].text(0.5, 0.5, 'Hours data not available',
                     ha='center', va='center', transform=axes[0].transAxes, fontsize=16)

    # Panel B: Productivity + Output
    if 'Y_per_N' in hp_cycles.columns and 'Y' in hp_cycles.columns:
        axes[1].plot(hp_cycles.index, hp_cycles['Y_per_N'], 'orange', linewidth=2.5,
                     label='Productivity (Y/N)')
        axes[1].plot(hp_cycles.index, hp_cycles['Y'], 'b--', linewidth=2, alpha=0.6, label='Output')
        axes[1].axhline(y=0, color='k', linestyle='-', linewidth=0.8, alpha=0.5)
        axes[1].set_ylabel('Percent', fontsize=16, fontweight='bold')
        axes[1].set_xlabel('Date', fontsize=16, fontweight='bold')
        axes[1].set_title('Productivity (Output per Hour)', fontsize=18, fontweight='bold')
        axes[1].legend(fontsize=14, loc='best')
        axes[1].grid(True, alpha=0.3, linestyle='--')
        axes[1].spines['top'].set_visible(False)
        axes[1].spines['right'].set_visible(False)
    else:
        axes[1].text(0.5, 0.5, 'Productivity data not available',
                     ha='center', va='center', transform=axes[1].transAxes, fontsize=16)

    plt.suptitle('Figure 3: Cyclical Components - Hours and Productivity',
                 fontsize=20, fontweight='bold', y=0.998)
    plt.tight_layout()
    out = DIR_FIGURES / 'figure3_hours_productivity.png'
    plt.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"  Saved: {out}\n")
    plt.close()


def create_figure4_with_output(hp_cycles):
    """
    Figure 4: Wages and Interest Rate - with Output overlay
    """
    print("Creating Figure 4...")

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    # Panel A: Real Wages + Output
    if 'w' in hp_cycles.columns and 'Y' in hp_cycles.columns:
        axes[0].plot(hp_cycles.index, hp_cycles['w'], 'darkred', linewidth=2.5, label='Real Wages')
        axes[0].plot(hp_cycles.index, hp_cycles['Y'], 'b--', linewidth=2, alpha=0.6, label='Output')
        axes[0].axhline(y=0, color='k', linestyle='-', linewidth=0.8, alpha=0.5)
        axes[0].set_ylabel('Percent', fontsize=16, fontweight='bold')
        axes[0].set_title('Real Wages', fontsize=18, fontweight='bold')
        axes[0].legend(fontsize=14, loc='best')
        axes[0].grid(True, alpha=0.3, linestyle='--')
        axes[0].spines['top'].set_visible(False)
        axes[0].spines['right'].set_visible(False)
    else:
        axes[0].text(0.5, 0.5, 'Wage data not available',
                     ha='center', va='center', transform=axes[0].transAxes, fontsize=16)

    # Panel B: Real Interest Rate + Output
    if 'r' in hp_cycles.columns and 'Y' in hp_cycles.columns:
        axes[1].plot(hp_cycles.index, hp_cycles['r'], 'darkblue', linewidth=2.5,
                     label='Real Interest Rate')
        axes[1].plot(hp_cycles.index, hp_cycles['Y'], 'b--', linewidth=2, alpha=0.6, label='Output')
        axes[1].axhline(y=0, color='k', linestyle='-', linewidth=0.8, alpha=0.5)
        axes[1].set_ylabel('Percent', fontsize=16, fontweight='bold')
        axes[1].set_xlabel('Date', fontsize=16, fontweight='bold')
        axes[1].set_title('Real Interest Rate', fontsize=18, fontweight='bold')
        axes[1].legend(fontsize=14, loc='best')
        axes[1].grid(True, alpha=0.3, linestyle='--')
        axes[1].spines['top'].set_visible(False)
        axes[1].spines['right'].set_visible(False)
    else:
        axes[1].text(0.5, 0.5, 'Interest rate data not available',
                     ha='center', va='center', transform=axes[1].transAxes, fontsize=16)

    plt.suptitle('Figure 4: Cyclical Components - Wages and Interest Rate',
                 fontsize=20, fontweight='bold', y=0.998)
    plt.tight_layout()
    out = DIR_FIGURES / 'figure4_wages_interest_rate.png'
    plt.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"  Saved: {out}\n")
    plt.close()


def create_figure5_solow_residual(hp_cycles):
    """
    Figure 5: Solow Residual - with Output overlay
    """
    print("Creating Figure 5...")

    fig, ax = plt.subplots(figsize=(14, 7))

    if 'A' in hp_cycles.columns and 'Y' in hp_cycles.columns:
        ax.plot(hp_cycles.index, hp_cycles['A'], 'darkgreen', linewidth=2.5,
                label='Solow Residual (TFP)')
        ax.plot(hp_cycles.index, hp_cycles['Y'], 'b--', linewidth=2, alpha=0.6, label='Output')
        ax.axhline(y=0, color='k', linestyle='-', linewidth=0.8, alpha=0.5)
        ax.set_ylabel('Percent', fontsize=16, fontweight='bold')
        ax.set_xlabel('Date', fontsize=16, fontweight='bold')
        ax.set_title('Figure 5: Solow Residual (Total Factor Productivity)',
                     fontsize=20, fontweight='bold', pad=20)
        ax.legend(fontsize=14, loc='best', frameon=True, shadow=True)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        plt.tight_layout()
        out = DIR_FIGURES / 'figure5_solow_residual.png'
        plt.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"  Saved: {out}\n")
        plt.close()
    else:
        print("  SKIPPED: Solow residual data not available\n")


def create_table1(hp_cycles):
    """
    Create Table 1: Business Cycle Statistics
    """
    print("="*70)
    print("Creating Table 1: Business Cycle Statistics")
    print("="*70)

    # Variable order and names
    variable_order = ['Y', 'C', 'I', 'N', 'Y_per_N', 'w', 'r', 'A']
    variable_names = {
        'Y': 'Output',
        'C': 'Consumption',
        'I': 'Investment',
        'N': 'Hours',
        'Y_per_N': 'Productivity',
        'w': 'Real Wage',
        'r': 'Real Interest Rate',
        'A': 'Solow Residual'
    }

    # Calculate statistics
    stats_rows = []

    if 'Y' in hp_cycles.columns:
        y_std = hp_cycles['Y'].std()
    else:
        y_std = 1.0

    for var in variable_order:
        if var not in hp_cycles.columns:
            continue

        series = hp_cycles[var].dropna()
        if len(series) < 2:
            continue

        std_dev = series.std()
        rel_std = std_dev / y_std if y_std > 0 else np.nan

        if 'Y' in hp_cycles.columns:
            corr_y = series.corr(hp_cycles['Y'])
        else:
            corr_y = np.nan

        autocorr = series.autocorr(lag=1)

        stats_rows.append({
            'Variable': variable_names.get(var, var),
            'Std Dev (%)': std_dev,
            'Relative Std Dev': rel_std,
            'Corr(x,Y)': corr_y,
            'Autocorr': autocorr,
        })

    stats_df = pd.DataFrame(stats_rows)

    # Display and save
    print("\n" + "="*70)
    print("Table 1: Business Cycle Statistics")
    print("="*70)
    print(stats_df.to_string(index=False, float_format='%.2f'))
    print("="*70 + "\n")

    stats_df.to_csv(DIR_TABLES / 'table1_business_cycle_statistics.csv', index=False, float_format='%.4f')
    print(f"  Saved: {DIR_TABLES / 'table1_business_cycle_statistics.csv'}")

    # Save formatted version
    with open(DIR_TABLES / 'table1_business_cycle_statistics.txt', 'w') as f:
        f.write("="*70 + "\n")
        f.write("Table 1: Business Cycle Statistics (HP-filtered data)\n")
        f.write("Replication of King & Rebelo (1999) with modern data (1947-2025)\n")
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

    print(f"  Saved: {DIR_TABLES / 'table1_business_cycle_statistics.txt'}\n")

    return stats_df


def create_comparison_table(stats_df):
    """Create comparison table with King-Rebelo results"""
    print("="*70)
    print("Creating Comparison with King-Rebelo (1999)")
    print("="*70)

    # King-Rebelo results (1954-1991)
    kr_results = {
        'Output': {'std': 1.81, 'corr_y': 1.00, 'autocorr': 0.84},
        'Consumption': {'std': 1.35, 'corr_y': 0.87, 'autocorr': 0.80},
        'Investment': {'std': 5.30, 'corr_y': 0.92, 'autocorr': 0.87},
        'Hours': {'std': 1.79, 'corr_y': 0.88, 'autocorr': 0.88},
        'Productivity': {'std': 1.02, 'corr_y': 0.72, 'autocorr': 0.69},
        'Real Wage': {'std': 0.68, 'corr_y': 0.17, 'autocorr': 0.66},
        'Real Interest Rate': {'std': 0.30, 'corr_y': 0.22, 'autocorr': 0.57},
        'Solow Residual': {'std': 0.98, 'corr_y': 0.87, 'autocorr': 0.68},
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

    comparison_df.to_csv(DIR_TABLES / 'table1_comparison_with_king_rebelo.csv', index=False, float_format='%.4f')
    print(f"  Saved: {DIR_TABLES / 'table1_comparison_with_king_rebelo.csv'}\n")

    return comparison_df


def main():
    """Main execution"""
    print("\n")
    print("="*70)
    print("Econ 211b Problem Set 1b - Create Improved Figures")
    print("="*70)
    print("\n")

    # Load data
    raw_data, log_levels, hp_cycles, hp_trends = load_data()

    # Create all figures
    create_figure1_panel_a(log_levels, hp_trends)
    create_figure2_with_output(hp_cycles)
    create_figure3_with_output(hp_cycles)
    create_figure4_with_output(hp_cycles)
    create_figure5_solow_residual(hp_cycles)

    # Create tables
    stats_df = create_table1(hp_cycles)
    comparison_df = create_comparison_table(stats_df)

    print("\n" + "="*70)
    print("All figures and tables completed!")
    print("="*70)
    print("\nGenerated files:")
    for fname in [
        DIR_FIGURES / 'figure1_panel_a_output_and_trend.png',
        DIR_FIGURES / 'figure2_output_investment_consumption.png',
        DIR_FIGURES / 'figure3_hours_productivity.png',
        DIR_FIGURES / 'figure4_wages_interest_rate.png',
        DIR_FIGURES / 'figure5_solow_residual.png',
        DIR_TABLES  / 'table1_business_cycle_statistics.csv',
        DIR_TABLES  / 'table1_business_cycle_statistics.txt',
        DIR_TABLES  / 'table1_comparison_with_king_rebelo.csv',
    ]:
        print(f"  - {fname}")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
