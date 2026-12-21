"""
Quick Strategy Comparison - Original vs Improved
"""

import requests
from datetime import date
from dateutil.relativedelta import relativedelta
import matplotlib.pyplot as plt
import pandas as pd

BASE_URL = "http://localhost:8000/api/v1/strategy_backtest/simulate"

def generate_periods(start_year=2022, end_year=2025):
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


def run_backtest(period, exclude_rules, sort_rules, min_trades=3):
    payload = {
        "selection_periods": [{"start_date": period["selection_start"], "end_date": period["selection_end"], "label": "3mo"}],
        "selection_combine_mode": "union",
        "selection_top_n": 10,
        "trading_start_date": period["trading_start"],
        "trading_end_date": period["trading_end"],
        "buy_indicator": "macd",
        "sell_indicator": "macd",
        "interval": "1d",
        "buy_threshold": 0,
        "sell_threshold": 0,
        "min_trades": min_trades,
        "stock_list": [],
        "market_cap": ["large_cap"],
        "stop_loss_pct": 5,
        "take_profit_pct": None,
        "exclude": exclude_rules,
        "sort": sort_rules
    }
    try:
        response = requests.post(BASE_URL, json=payload, timeout=300)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        print(f"  Error: {e}")
        return None


def extract_metrics(result):
    if not result or "error" in result:
        return None
    selection = result.get("selection_phase", {}).get("aggregate_selection_performance", {})
    trading = result.get("trading_phase", {}).get("aggregate_performance", {})
    return {
        "selection_return": selection.get("avg_return_percentage", 0),
        "trading_return": trading.get("avg_return_percentage", 0),
        "selection_success": selection.get("avg_success_rate", 0),
        "trading_success": trading.get("avg_success_rate", 0)
    }


# Define strategies
STRATEGIES = {
    "original": {
        "name": "Original (success_rate first, 100% allowed)",
        "sort": [{"field": "success_rate", "order": "desc"}, {"field": "return_percentage", "order": "desc"}],
        "exclude": [],
        "min_trades": 3
    },
    "improved": {
        "name": "Improved (return first, exclude 95%+ success, min 5 trades)",
        "sort": [{"field": "return_percentage", "order": "desc"}, {"field": "success_rate", "order": "desc"}],
        "exclude": [{"field": "success_rate", "operator": ">=", "value": 95}],
        "min_trades": 5
    }
}

def main():
    print("Generating periods...")
    periods = generate_periods(2022, 2025)
    print(f"Running {len(periods)} periods for 2 strategies\n")

    all_results = {}
    for strat_key, strat in STRATEGIES.items():
        print(f"\n{'='*60}")
        print(f"Strategy: {strat['name']}")
        print('='*60)
        results = []
        for i, period in enumerate(periods):
            print(f"  [{i+1}/{len(periods)}] {period['label']}...", end=" ", flush=True)
            result = run_backtest(period, strat["exclude"], strat["sort"], strat["min_trades"])
            metrics = extract_metrics(result)
            if metrics:
                results.append({"period": period["label"], **metrics})
                print(f"Sel: {metrics['selection_return']:.1f}%, Trade: {metrics['trading_return']:.1f}%")
            else:
                print("Failed")
        all_results[strat_key] = results

    # Summary
    print("\n" + "="*80)
    print("COMPARISON SUMMARY")
    print("="*80)
    for strat_key, results in all_results.items():
        if not results:
            continue
        df = pd.DataFrame(results)
        pos_periods = (df['trading_return'] > 0).sum()
        print(f"\n{STRATEGIES[strat_key]['name']}:")
        print(f"  Avg Selection Return: {df['selection_return'].mean():.2f}%")
        print(f"  Avg Trading Return:   {df['trading_return'].mean():.2f}%")
        print(f"  Avg Selection Success: {df['selection_success'].mean():.1f}%")
        print(f"  Avg Trading Success:   {df['trading_success'].mean():.1f}%")
        print(f"  Positive Trading Periods: {pos_periods}/{len(df)} ({100*pos_periods/len(df):.0f}%)")

    # Create chart
    fig, ax = plt.subplots(figsize=(14, 6))
    width = 0.35

    orig_df = pd.DataFrame(all_results.get('original', []))
    impr_df = pd.DataFrame(all_results.get('improved', []))

    if not orig_df.empty and not impr_df.empty:
        x = range(len(orig_df))
        ax.bar([i - width/2 for i in x], orig_df['trading_return'], width, label='Original', color='coral', alpha=0.8)
        ax.bar([i + width/2 for i in x], impr_df['trading_return'], width, label='Improved', color='green', alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(orig_df['period'], rotation=45, ha='right')
        ax.set_ylabel('Trading Period Return (%)')
        ax.set_title('Original vs Improved Strategy: Trading Period Returns')
        ax.legend()
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig('strategy_comparison.png', dpi=150, bbox_inches='tight')
        print("\nChart saved to strategy_comparison.png")

if __name__ == "__main__":
    main()
