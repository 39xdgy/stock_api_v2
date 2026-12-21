"""
Improved Strategy Backtest Analysis

Tests with better filtering to reduce overfitting:
1. Exclude 100% success rate stocks (likely overfitting)
2. Require minimum trades for statistical significance
3. Sort by return_percentage first (more predictive than success_rate)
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

        if trading_end > end_date:
            break

        periods.append({
            "selection_start": selection_start.isoformat(),
            "selection_end": selection_end.isoformat(),
            "trading_start": trading_start.isoformat(),
            "trading_end": trading_end.isoformat(),
            "label": f"{selection_start.strftime('%Y-%m')}"
        })

        current_date = current_date + relativedelta(months=3)

    return periods


def run_backtest(period, strategy_name, payload_modifier):
    """Run a single backtest for the given period with modified payload."""
    base_payload = {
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
        "sort": []
    }

    # Apply strategy-specific modifications
    payload = payload_modifier(base_payload)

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


# Strategy definitions
STRATEGIES = {
    "original": {
        "name": "Original (success_rate first)",
        "modifier": lambda p: {
            **p,
            "sort": [
                {"field": "success_rate", "order": "desc"},
                {"field": "return_percentage", "order": "desc"}
            ],
            "exclude": []
        }
    },
    "return_first": {
        "name": "Return First (return_pct first)",
        "modifier": lambda p: {
            **p,
            "sort": [
                {"field": "return_percentage", "order": "desc"},
                {"field": "success_rate", "order": "desc"}
            ],
            "exclude": []
        }
    },
    "no_perfect": {
        "name": "No Perfect (exclude 100% success)",
        "modifier": lambda p: {
            **p,
            "sort": [
                {"field": "return_percentage", "order": "desc"},
                {"field": "success_rate", "order": "desc"}
            ],
            "exclude": [
                {"field": "success_rate", "operator": ">=", "value": 100}
            ]
        }
    },
    "min_6_trades": {
        "name": "Min 6 Trades (more data points)",
        "modifier": lambda p: {
            **p,
            "min_trades": 6,
            "sort": [
                {"field": "return_percentage", "order": "desc"},
                {"field": "success_rate", "order": "desc"}
            ],
            "exclude": [
                {"field": "success_rate", "operator": ">=", "value": 95}
            ]
        }
    },
    "balanced": {
        "name": "Balanced (60-90% success, high return)",
        "modifier": lambda p: {
            **p,
            "min_trades": 5,
            "sort": [
                {"field": "return_percentage", "order": "desc"}
            ],
            "exclude": [
                {"field": "success_rate", "operator": ">=", "value": 95},
                {"field": "success_rate", "operator": "<", "value": 60}
            ]
        }
    }
}


def run_strategy_comparison():
    """Run all strategies and compare results."""
    print("Generating periods...")
    periods = generate_periods(2022, 2025)
    print(f"Will run {len(periods)} periods for each strategy\n")

    all_results = {}

    for strategy_key, strategy_config in STRATEGIES.items():
        print(f"\n{'='*60}")
        print(f"Testing Strategy: {strategy_config['name']}")
        print('='*60)

        results = []
        for i, period in enumerate(periods):
            print(f"  [{i+1}/{len(periods)}] {period['label']}...", end=" ")

            result = run_backtest(period, strategy_key, strategy_config["modifier"])
            metrics = extract_metrics(result, period['label'])

            if metrics:
                results.append(metrics)
                print(f"Selection: {metrics['selection_avg_return']:.1f}%, Trading: {metrics['trading_avg_return']:.1f}%")
            else:
                print("Failed")

        all_results[strategy_key] = results

    return all_results


def create_comparison_chart(all_results):
    """Create comparison charts for all strategies."""
    fig, axes = plt.subplots(2, 1, figsize=(16, 12))

    colors = ['steelblue', 'coral', 'green', 'purple', 'orange']
    strategies = list(all_results.keys())

    # Chart 1: Trading Returns by Strategy
    ax1 = axes[0]
    width = 0.15
    periods = [r['period'] for r in all_results['original']] if 'original' in all_results else []

    for idx, (strategy_key, results) in enumerate(all_results.items()):
        if not results:
            continue
        df = pd.DataFrame(results)
        x = range(len(df))
        offset = (idx - len(strategies)/2) * width
        bars = ax1.bar([i + offset for i in x], df['trading_avg_return'], width,
                       label=STRATEGIES[strategy_key]['name'], alpha=0.8, color=colors[idx % len(colors)])

    ax1.set_xlabel('Period Start')
    ax1.set_ylabel('Trading Period Return (%)')
    ax1.set_title('Strategy Comparison: Trading Period Returns')
    ax1.set_xticks(range(len(periods)))
    ax1.set_xticklabels(periods, rotation=45, ha='right')
    ax1.legend(loc='upper left', fontsize=8)
    ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax1.grid(axis='y', alpha=0.3)

    # Chart 2: Summary Statistics
    ax2 = axes[1]
    summary_data = []
    for strategy_key, results in all_results.items():
        if not results:
            continue
        df = pd.DataFrame(results)
        summary_data.append({
            'strategy': STRATEGIES[strategy_key]['name'],
            'avg_selection_return': df['selection_avg_return'].mean(),
            'avg_trading_return': df['trading_avg_return'].mean(),
            'avg_selection_success': df['selection_avg_success_rate'].mean(),
            'avg_trading_success': df['trading_avg_success_rate'].mean(),
            'positive_trading_periods': (df['trading_avg_return'] > 0).sum(),
            'total_periods': len(df)
        })

    summary_df = pd.DataFrame(summary_data)

    x = range(len(summary_df))
    width = 0.35

    bars1 = ax2.bar([i - width/2 for i in x], summary_df['avg_selection_return'], width,
                    label='Avg Selection Return %', color='steelblue', alpha=0.8)
    bars2 = ax2.bar([i + width/2 for i in x], summary_df['avg_trading_return'], width,
                    label='Avg Trading Return %', color='coral', alpha=0.8)

    ax2.set_ylabel('Average Return (%)')
    ax2.set_title('Strategy Summary: Selection vs Trading Period Average Returns')
    ax2.set_xticks(x)
    ax2.set_xticklabels([s['strategy'] for s in summary_data], rotation=15, ha='right')
    ax2.legend()
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax2.grid(axis='y', alpha=0.3)

    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax2.annotate(f'{height:.1f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        height = bar.get_height()
        ax2.annotate(f'{height:.1f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig('backtest_comparison.png', dpi=150, bbox_inches='tight')
    print("\nChart saved to backtest_comparison.png")
    plt.close()

    return summary_df


def main():
    all_results = run_strategy_comparison()

    print("\n" + "="*80)
    print("STRATEGY COMPARISON SUMMARY")
    print("="*80)

    for strategy_key, results in all_results.items():
        if not results:
            continue
        df = pd.DataFrame(results)
        positive_periods = (df['trading_avg_return'] > 0).sum()
        print(f"\n{STRATEGIES[strategy_key]['name']}:")
        print(f"  Avg Selection Return: {df['selection_avg_return'].mean():.2f}%")
        print(f"  Avg Trading Return:   {df['trading_avg_return'].mean():.2f}%")
        print(f"  Avg Selection Success: {df['selection_avg_success_rate'].mean():.1f}%")
        print(f"  Avg Trading Success:   {df['trading_avg_success_rate'].mean():.1f}%")
        print(f"  Positive Trading Periods: {positive_periods}/{len(df)} ({100*positive_periods/len(df):.0f}%)")

    summary_df = create_comparison_chart(all_results)

    # Save detailed results
    for strategy_key, results in all_results.items():
        if results:
            pd.DataFrame(results).to_csv(f'backtest_{strategy_key}.csv', index=False)

    print("\nDetailed results saved to CSV files.")


if __name__ == "__main__":
    main()
