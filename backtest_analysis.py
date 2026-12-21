"""
Strategy Backtest Analysis Script

Runs multiple backtests with rolling 3-month selection and 3-month trading periods.
"""

import requests
import json
from datetime import date
from dateutil.relativedelta import relativedelta
import matplotlib.pyplot as plt
import pandas as pd

BASE_URL = "http://localhost:8000/api/v1/strategy_backtest/simulate"

def generate_periods(start_year=2022, end_year=2025):
    """Generate all 3-month selection + 3-month trading period pairs."""
    periods = []
    current_date = date(start_year, 1, 1)
    end_date = date(end_year, 12, 31)

    while True:
        selection_start = current_date
        selection_end = current_date + relativedelta(months=3) - relativedelta(days=1)
        trading_start = current_date + relativedelta(months=3)
        trading_end = current_date + relativedelta(months=6) - relativedelta(days=1)

        # Stop if trading period goes beyond end date
        if trading_end > end_date:
            break

        periods.append({
            "selection_start": selection_start.isoformat(),
            "selection_end": selection_end.isoformat(),
            "trading_start": trading_start.isoformat(),
            "trading_end": trading_end.isoformat(),
            "label": f"{selection_start.strftime('%Y-%m')}"
        })

        # Move to next quarter
        current_date = current_date + relativedelta(months=3)

    return periods

def run_backtest(period):
    """Run a single backtest for the given period."""
    payload = {
        "selection_periods": [
            {
                "start_date": period["selection_start"],
                "end_date": period["selection_end"],
                "label": "3mo"
            }
        ],
        "selection_combine_mode": "union",
        "selection_top_n": 10,
        "trading_start_date": period["trading_start"],
        "trading_end_date": period["trading_end"],
        "buy_indicator": "macd",
        "sell_indicator": "macd",
        "interval": "1d",
        "buy_threshold": 0,
        "sell_threshold": 0,
        "min_trades": 3,
        "stock_list": [],
        "market_cap": ["large_cap"],
        "stop_loss_pct": 5,
        "take_profit_pct": None,
        "exclude": [],
        "sort": [
            {"field": "success_rate", "order": "desc"},
            {"field": "return_percentage", "order": "desc"}
        ]
    }

    try:
        response = requests.post(BASE_URL, json=payload, timeout=300)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        print(f"Error for period {period['label']}: {e}")
        return None

def extract_metrics(result, period_label):
    """Extract relevant metrics from backtest result."""
    if not result or "error" in result:
        return None

    try:
        selection_summary = result.get("selection_phase", {}).get("aggregate_selection_performance", {})
        trading_summary = result.get("trading_phase", {}).get("aggregate_performance", {})

        return {
            "period": period_label,
            "selection_avg_return": selection_summary.get("avg_return_percentage", 0),
            "trading_avg_return": trading_summary.get("avg_return_percentage", 0),
            "selection_avg_success_rate": selection_summary.get("avg_success_rate", 0),
            "trading_avg_success_rate": trading_summary.get("avg_success_rate", 0)
        }
    except Exception as e:
        print(f"Error extracting metrics for {period_label}: {e}")
        return None

def create_chart(df):
    """Create a chart showing the backtest results."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

    x = range(len(df))
    width = 0.35

    # Chart 1: Returns
    bars1 = ax1.bar([i - width/2 for i in x], df['selection_avg_return'], width,
                    label='Selection Period Return %', color='steelblue', alpha=0.8)
    bars2 = ax1.bar([i + width/2 for i in x], df['trading_avg_return'], width,
                    label='Trading Period Return %', color='coral', alpha=0.8)

    ax1.set_xlabel('Period Start')
    ax1.set_ylabel('Average Return (%)')
    ax1.set_title('Strategy Backtest: Selection vs Trading Period Returns (3-month rolling)')
    ax1.set_xticks(x)
    ax1.set_xticklabels(df['period'], rotation=45, ha='right')
    ax1.legend()
    ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax1.grid(axis='y', alpha=0.3)

    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax1.annotate(f'{height:.1f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        height = bar.get_height()
        ax1.annotate(f'{height:.1f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)

    # Chart 2: Success Rates
    bars3 = ax2.bar([i - width/2 for i in x], df['selection_avg_success_rate'], width,
                    label='Selection Period Success Rate %', color='steelblue', alpha=0.8)
    bars4 = ax2.bar([i + width/2 for i in x], df['trading_avg_success_rate'], width,
                    label='Trading Period Success Rate %', color='coral', alpha=0.8)

    ax2.set_xlabel('Period Start')
    ax2.set_ylabel('Average Success Rate (%)')
    ax2.set_title('Strategy Backtest: Selection vs Trading Period Success Rates (3-month rolling)')
    ax2.set_xticks(x)
    ax2.set_xticklabels(df['period'], rotation=45, ha='right')
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)

    # Add value labels on bars
    for bar in bars3:
        height = bar.get_height()
        ax2.annotate(f'{height:.1f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)
    for bar in bars4:
        height = bar.get_height()
        ax2.annotate(f'{height:.1f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig('backtest_results.png', dpi=150, bbox_inches='tight')
    print("Chart saved to backtest_results.png")
    plt.close()

def main():
    print("Generating periods...")
    periods = generate_periods(2022, 2025)
    print(f"Running {len(periods)} backtests...")

    results = []
    for i, period in enumerate(periods):
        print(f"[{i+1}/{len(periods)}] Running backtest for {period['label']} "
              f"(Selection: {period['selection_start']} to {period['selection_end']}, "
              f"Trading: {period['trading_start']} to {period['trading_end']})")

        result = run_backtest(period)
        metrics = extract_metrics(result, period['label'])

        if metrics:
            results.append(metrics)
            print(f"  -> Selection Return: {metrics['selection_avg_return']:.2f}%, "
                  f"Trading Return: {metrics['trading_avg_return']:.2f}%")
        else:
            print(f"  -> Failed to get metrics")

    if not results:
        print("No results to display")
        return

    # Create DataFrame
    df = pd.DataFrame(results)

    # Print summary table
    print("\n" + "="*100)
    print("BACKTEST RESULTS SUMMARY")
    print("="*100)
    print(df.to_string(index=False))
    print("="*100)

    # Calculate overall averages
    print(f"\nOverall Averages:")
    print(f"  Selection Period Avg Return: {df['selection_avg_return'].mean():.2f}%")
    print(f"  Trading Period Avg Return: {df['trading_avg_return'].mean():.2f}%")
    print(f"  Selection Period Avg Success Rate: {df['selection_avg_success_rate'].mean():.2f}%")
    print(f"  Trading Period Avg Success Rate: {df['trading_avg_success_rate'].mean():.2f}%")

    # Create chart
    print("\nCreating chart...")
    create_chart(df)

    # Save data to CSV
    df.to_csv('backtest_results.csv', index=False)
    print("Data saved to backtest_results.csv")

if __name__ == "__main__":
    main()
