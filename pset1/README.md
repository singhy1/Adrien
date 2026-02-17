# Econ 211b Problem Set 1b - King & Rebelo Replication

## Overview

This project replicates the business cycle facts from King & Rebelo (1999) using modern data (1947-2025).

## Structure

The analysis is split into two scripts:

### 1. Data Preparation (`01_data_preparation.py`)
- Downloads macroeconomic data from FRED
- Converts all series to quarterly frequency
- Applies HP filter (λ=1600) to log-transformed data
- Saves clean datasets ready for analysis

**Run this first:**
```bash
python 01_data_preparation.py
```

### 2. Figures and Tables (`02_replicate_king_rebelo.py`)
- Loads preprocessed data
- Replicates King & Rebelo figures and tables
- Creates comparison with original results

**Run this second:**
```bash
python 02_replicate_king_rebelo.py
```

## Generated Files

### Data Files
- `data_quarterly_raw.csv` - Raw quarterly data (levels)
- `data_log_levels.csv` - Log-transformed data
- `data_hp_cycles.csv` - HP cyclical components (% deviations from trend)
- `data_hp_trends.csv` - HP trend components (in logs)
- `data_metadata.txt` - Dataset metadata and documentation

### Figures (Replicating King & Rebelo 1999)

1. **Figure 1, Panel A** - `figure1_panel_a_output_and_trend.png`
   - Log output and HP trend
   - Shows smooth trend extraction from the data

2. **Figure 2** - `figure2_output_investment_consumption.png`
   - Cyclical components of Output, Investment, and Consumption
   - Investment is much more volatile than output
   - Consumption is smoother than output

3. **Figure 3** - `figure3_hours_productivity.png`
   - Cyclical components of Hours and Productivity
   - NOTE: Hours data not available in current implementation

4. **Figure 4** - `figure4_wages_interest_rate.png`
   - Cyclical components of Real Wages and Real Interest Rate
   - NOTE: Real interest rate data needs improvement

### Tables

1. **Table 1** - `table1_business_cycle_statistics.csv` (and `.txt`)
   - Standard deviations, correlations, and autocorrelations
   - Replicates King & Rebelo Table 1 format

2. **Comparison Table** - `table1_comparison_with_king_rebelo.csv`
   - Side-by-side comparison: Our results (1947-2025) vs. King & Rebelo (1954-1991)

## Key Results

### Business Cycle Statistics (1947-2025)

| Variable | Std Dev (%) | Rel. Std Dev | Corr with Y | Autocorr |
|----------|-------------|--------------|-------------|----------|
| Output | 1.63 | 1.00 | 1.00 | 0.79 |
| Consumption | 1.42 | 0.87 | 0.70 | 0.69 |
| Investment | 7.09 | 4.36 | 0.82 | 0.78 |
| Real Wage | 1.08 | 0.67 | -0.14 | 0.77 |

### Comparison with King & Rebelo (1954-1991)

| Variable | Our σ | K-R σ | Our Corr(Y) | K-R Corr(Y) |
|----------|-------|-------|-------------|-------------|
| Output | 1.63 | 1.81 | 1.00 | 1.00 |
| Consumption | 1.42 | 1.35 | 0.70 | 0.87 |
| Investment | 7.09 | 5.30 | 0.82 | 0.92 |
| Real Wage | 1.08 | 0.68 | -0.14 | 0.17 |

**Key Differences:**
- **Investment more volatile**: Our data (1947-2025) includes Great Recession → higher volatility
- **Lower correlations with output**: Different sample period and data vintages
- **Real wage**: Higher volatility, more countercyclical

## Methodology

### HP Filter Implementation

Following King & Rebelo (1999) and standard RBC practice:

1. **Take logarithms** of all variables (except real interest rate)
2. **Apply HP filter** (λ=1600) to log series
3. **Express cycles as percentages**: Multiply cyclical component by 100
4. **Calculate statistics** on percentage deviations

### Key Formula

For most variables x (except interest rate):
```
log(x_t) = trend_t + cycle_t
```

The cyclical component `cycle_t × 100` represents the percentage deviation from trend.

### Data Sources (FRED)

- **GDP**: GDPC1
- **Consumption**: PCEC
- **Investment**: GPDIC1
- **Real Wages**: COMPNFB
- **Capital Stock**: K1PTOTL1ES000 (for Solow residual calculation)
- **Employment & Hours**: PAYEMS, PRS85006023
- **Interest Rate**: TB3MS (3-month T-bill) minus inflation

## Notes and Limitations

### Current Limitations

1. **Missing Variables**:
   - Hours data (Employment × Hours per worker) needs fixing
   - Real interest rate calculation needs improvement
   - Capital stock interpolation needs refinement

2. **Solow Residual**: Cannot be calculated without Hours and Capital data

3. **Sample Period**:
   - Our data: 1947-2025 (includes Great Recession, COVID)
   - King & Rebelo: 1954-1991 (more stable period)
   - This explains some differences in volatility

### To Do (for completing the problem set)

1. Fix employment and hours data download/conversion
2. Improve real interest rate calculation
3. Calculate Solow residual (TFP)
4. Add labor productivity (Y/N)
5. Consider per capita adjustments
6. Restrict sample to match King-Rebelo period for better comparison

## References

King, R. G., & Rebelo, S. T. (1999). Resuscitating real business cycles. *Handbook of Macroeconomics*, 1, 927-1007.

## Authors

Problem Set 1b - Econ 211b
Date: February 2026
