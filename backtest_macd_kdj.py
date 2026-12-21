"""
MACD + KDJ Combination Strategy Comparison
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


def run_backtest(period, buy_indicator, sell_indicator, buy_threshold=None, sell_threshold=None, min_trades=3):
    payload = {
        "selection_periods": [{"start_date": period["selection_start"], "end_date": period["selection_end"], "label": "3mo"}],
        "selection_combine_mode": "union",
        "selection_top_n": 10,
        "trading_start_date": period["trading_start"],
        "trading_end_date": period["trading_end"],
        "buy_indicator": buy_indicator,
        "sell_indicator": sell_indicator,
        "interval": "1d",
        "buy_threshold": buy_threshold,
        "sell_threshold": sell_threshold,
        "min_trades": min_trades,
        "stock_list": [],
        "market_cap": ["large_cap"],
        "stop_loss_pct": 5,
        "take_profit_pct": None,
        "exclude": [{"field": "success_rate", "operator": ">=", "value": 95}],
        "sort": [{"field": "return_percentage", "order": "desc"}, {"field": "success_rate", "order": "desc"}]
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
        "trading_success": trading.get("avg_success_rate", 0),
        "total_trades": trading.get("total_trades", 0)
    }


# Define strategies - different MACD + KDJ combinations
STRATEGIES = {
    "macd_macd": {
        "name": "MACD Buy + MACD Sell",
        "buy_indicator": "macd",
        "sell_indicator": "macd",
        "buy_threshold": None,
        "sell_threshold": None
    },
    "kdj_kdj": {
        "name": "KDJ Buy + KDJ Sell (20/80)",
        "buy_indicator": "kdj",
        "sell_indicator": "kdj",
        "buy_threshold": 20,
        "sell_threshold": 80
    },
    "macd_buy_kdj_sell": {
        "name": "MACD Buy + KDJ Sell",
        "buy_indicator": "macd",
        "sell_indicator": "kdj",
        "buy_threshold": None,
        "sell_threshold": 80
    },
    "kdj_buy_macd_sell": {
        "name": "KDJ Buy + MACD Sell",
        "buy_indicator": "kdj",
        "sell_indicator": "macd",
        "buy_threshold": 20,
        "sell_threshold": None
    },
    "kdj_30_70": {
        "name": "KDJ Buy + KDJ Sell (30/70 - tighter)",
        "buy_indicator": "kdj",
        "sell_indicator": "kdj",
        "buy_threshold": 30,
        "sell_threshold": 70
    }
}

def main():
    print("Generating periods...")
    periods = generate_periods(2022, 2025)
    print(f"Running {len(periods)} periods for {len(STRATEGIES)} strategies\n")

    all_results = {}
    for strat_key, strat in STRATEGIES.items():
        print(f"\n{'='*60}")
        print(f"Strategy: {strat['name']}")
        print('='*60)
        results = []
        for i, period in enumerate(periods):
            print(f"  [{i+1}/{len(periods)}] {period['label']}...", end=" ", flush=True)
            result = run_backtest(
                period,
                strat["buy_indicator"],
                strat["sell_indicator"],
                strat["buy_threshold"],
                strat["sell_threshold"]
            )
            metrics = extract_metrics(result)
            if metrics:
                results.append({"period": period["label"], **metrics})
                print(f"Sel: {metrics['selection_return']:.1f}%, Trade: {metrics['trading_return']:.1f}%, Trades: {metrics['total_trades']}")
            else:
                print("Failed")
        all_results[strat_key] = results

    # Summary
    print("\n" + "="*100)
    print("MACD + KDJ COMBINATION COMPARISON SUMMARY")
    print("="*100)

    summary_data = []
    for strat_key, results in all_results.items():
        if not results:
            continue
        df = pd.DataFrame(results)
        pos_periods = (df['trading_return'] > 0).sum()
        avg_trades = df['total_trades'].mean()

        summary = {
            'Strategy': STRATEGIES[strat_key]['name'],
            'Sel Return': f"{df['selection_return'].mean():.2f}%",
            'Trade Return': f"{df['trading_return'].mean():.2f}%",
            'Sel Success': f"{df['selection_success'].mean():.1f}%",
            'Trade Success': f"{df['trading_success'].mean():.1f}%",
            'Positive Periods': f"{pos_periods}/{len(df)} ({100*pos_periods/len(df):.0f}%)",
            'Avg Trades': f"{avg_trades:.0f}"
        }
        summary_data.append(summary)

        print(f"\n{STRATEGIES[strat_key]['name']}:")
        print(f"  Avg Selection Return: {df['selection_return'].mean():.2f}%")
        print(f"  Avg Trading Return:   {df['trading_return'].mean():.2f}%")
        print(f"  Avg Selection Success: {df['selection_success'].mean():.1f}%")
        print(f"  Avg Trading Success:   {df['trading_success'].mean():.1f}%")
        print(f"  Positive Trading Periods: {pos_periods}/{len(df)} ({100*pos_periods/len(df):.0f}%)")
        print(f"  Avg Total Trades: {avg_trades:.0f}")

    # Create comparison chart
    fig, axes = plt.subplots(2, 1, figsize=(16, 10))

    # Chart 1: Trading returns by period
    ax1 = axes[0]
    colors = ['coral', 'steelblue', 'green', 'purple', 'orange']
    width = 0.15

    first_results = list(all_results.values())[0] if all_results else []
    if first_results:
        x = range(len(first_results))
        for idx, (strat_key, results) in enumerate(all_results.items()):
            if results:
                df = pd.DataFrame(results)
                offset = (idx - len(STRATEGIES)/2 + 0.5) * width
                ax1.bar([i + offset for i in x], df['trading_return'], width,
                       label=STRATEGIES[strat_key]['name'], alpha=0.8, color=colors[idx % len(colors)])

        ax1.set_xticks(x)
        ax1.set_xticklabels([r['period'] for r in first_results], rotation=45, ha='right')
        ax1.set_ylabel('Trading Period Return (%)')
        ax1.set_title('MACD + KDJ Combinations: Trading Period Returns')
        ax1.legend(loc='upper left', fontsize=8)
        ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax1.grid(axis='y', alpha=0.3)

    # Chart 2: Summary comparison
    ax2 = axes[1]
    strategy_names = [STRATEGIES[k]['name'] for k in all_results.keys()]
    trading_returns = [pd.DataFrame(r)['trading_return'].mean() for r in all_results.values()]
    trading_success = [pd.DataFrame(r)['trading_success'].mean() for r in all_results.values()]

    x = range(len(strategy_names))
    width = 0.35

    bars1 = ax2.bar([i - width/2 for i in x], trading_returns, width, label='Avg Trading Return %', color='green', alpha=0.8)
    bars2 = ax2.bar([i + width/2 for i in x], trading_success, width, label='Avg Trading Success %', color='steelblue', alpha=0.8)

    ax2.set_xticks(x)
    ax2.set_xticklabels(strategy_names, rotation=15, ha='right', fontsize=9)
    ax2.set_ylabel('Percentage')
    ax2.set_title('Strategy Summary: Trading Return vs Success Rate')
    ax2.legend()
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax2.grid(axis='y', alpha=0.3)

    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax2.annotate(f'{height:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        height = bar.get_height()
        ax2.annotate(f'{height:.0f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig('macd_kdj_comparison.png', dpi=150, bbox_inches='tight')
    print("\n\nChart saved to macd_kdj_comparison.png")

    # Save to CSV
    pd.DataFrame(summary_data).to_csv('macd_kdj_summary.csv', index=False)
    print("Summary saved to macd_kdj_summary.csv")

if __name__ == "__main__":
    main()
