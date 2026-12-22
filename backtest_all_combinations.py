"""
Comprehensive Strategy Comparison: MACD, KDJ, RSI and Combinations

Tests all single indicators and confirmation modes (e.g., macd+kdj)
"""

import requests
from datetime import date
from dateutil.relativedelta import relativedelta
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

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
        return {"error": str(e)}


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


# Define all strategies to test
STRATEGIES = {
    # Single indicators
    "macd": {
        "name": "MACD only",
        "buy": "macd", "sell": "macd",
        "buy_th": None, "sell_th": None
    },
    "kdj_20_80": {
        "name": "KDJ (20/80)",
        "buy": "kdj", "sell": "kdj",
        "buy_th": 20, "sell_th": 80
    },
    "kdj_30_70": {
        "name": "KDJ (30/70)",
        "buy": "kdj", "sell": "kdj",
        "buy_th": 30, "sell_th": 70
    },
    "rsi_30_70": {
        "name": "RSI (30/70)",
        "buy": "rsi", "sell": "rsi",
        "buy_th": 30, "sell_th": 70
    },
    "rsi_20_80": {
        "name": "RSI (20/80)",
        "buy": "rsi", "sell": "rsi",
        "buy_th": 20, "sell_th": 80
    },

    # Mixed indicators (buy with one, sell with another)
    "macd_buy_kdj_sell": {
        "name": "MACD buy + KDJ sell",
        "buy": "macd", "sell": "kdj",
        "buy_th": None, "sell_th": 70
    },
    "kdj_buy_macd_sell": {
        "name": "KDJ buy + MACD sell",
        "buy": "kdj", "sell": "macd",
        "buy_th": 30, "sell_th": None
    },
    "macd_buy_rsi_sell": {
        "name": "MACD buy + RSI sell",
        "buy": "macd", "sell": "rsi",
        "buy_th": None, "sell_th": 70
    },
    "rsi_buy_macd_sell": {
        "name": "RSI buy + MACD sell",
        "buy": "rsi", "sell": "macd",
        "buy_th": 30, "sell_th": None
    },

    # Confirmation mode (both must agree)
    "macd_kdj_confirm": {
        "name": "MACD+KDJ confirm",
        "buy": "macd+kdj", "sell": "macd+kdj",
        "buy_th": 30, "sell_th": 70
    },
    "macd_rsi_confirm": {
        "name": "MACD+RSI confirm",
        "buy": "macd+rsi", "sell": "macd+rsi",
        "buy_th": 30, "sell_th": 70
    },
    "kdj_rsi_confirm": {
        "name": "KDJ+RSI confirm",
        "buy": "kdj+rsi", "sell": "kdj+rsi",
        "buy_th": 30, "sell_th": 70
    },

    # Triple confirmation
    "triple_confirm": {
        "name": "MACD+KDJ+RSI confirm",
        "buy": "macd+kdj+rsi", "sell": "macd+kdj+rsi",
        "buy_th": 30, "sell_th": 70
    },
}


def main():
    print("Generating periods...")
    periods = generate_periods(2022, 2025)
    print(f"Running {len(periods)} periods for {len(STRATEGIES)} strategies")
    print(f"Total backtests: {len(periods) * len(STRATEGIES)}\n")

    all_results = {}

    for strat_key, strat in STRATEGIES.items():
        print(f"\n{'='*60}")
        print(f"Strategy: {strat['name']}")
        print(f"  Buy: {strat['buy']}, Sell: {strat['sell']}")
        print('='*60)

        results = []
        for i, period in enumerate(periods):
            print(f"  [{i+1}/{len(periods)}] {period['label']}...", end=" ", flush=True)
            result = run_backtest(
                period,
                strat["buy"],
                strat["sell"],
                strat["buy_th"],
                strat["sell_th"]
            )
            metrics = extract_metrics(result)
            if metrics:
                results.append({"period": period["label"], **metrics})
                print(f"Trade: {metrics['trading_return']:.1f}%, Trades: {metrics['total_trades']}")
            else:
                error_msg = result.get("error", "Unknown") if isinstance(result, dict) else "Failed"
                print(f"Error: {error_msg[:50]}")

        all_results[strat_key] = results

    # Generate summary
    print("\n" + "="*120)
    print("COMPREHENSIVE STRATEGY COMPARISON SUMMARY")
    print("="*120)

    summary_data = []
    for strat_key, results in all_results.items():
        if not results:
            continue
        df = pd.DataFrame(results)
        pos_periods = (df['trading_return'] > 0).sum()
        avg_trades = df['total_trades'].mean()

        summary = {
            'Key': strat_key,
            'Strategy': STRATEGIES[strat_key]['name'],
            'Avg Trade Return': df['trading_return'].mean(),
            'Trade Success': df['trading_success'].mean(),
            'Positive Periods': f"{pos_periods}/{len(df)}",
            'Pos %': 100 * pos_periods / len(df),
            'Avg Trades': avg_trades
        }
        summary_data.append(summary)

    # Sort by trading return
    summary_df = pd.DataFrame(summary_data)
    summary_df = summary_df.sort_values('Avg Trade Return', ascending=False)

    print("\nRanked by Average Trading Return:\n")
    print(f"{'Rank':<5} {'Strategy':<25} {'Avg Return':<12} {'Pos Periods':<15} {'Success %':<12} {'Avg Trades':<10}")
    print("-" * 85)
    for rank, (_, row) in enumerate(summary_df.iterrows(), 1):
        print(f"{rank:<5} {row['Strategy']:<25} {row['Avg Trade Return']:>8.2f}%   {row['Positive Periods']:<15} {row['Trade Success']:>8.1f}%   {row['Avg Trades']:>8.0f}")

    # Create chart
    fig, axes = plt.subplots(2, 1, figsize=(18, 12))

    # Chart 1: Trading returns comparison (bar chart)
    ax1 = axes[0]
    colors = plt.cm.tab20(np.linspace(0, 1, len(summary_df)))

    x = range(len(summary_df))
    bars = ax1.bar(x, summary_df['Avg Trade Return'], color=colors, alpha=0.8)

    ax1.set_xticks(x)
    ax1.set_xticklabels(summary_df['Strategy'], rotation=45, ha='right', fontsize=9)
    ax1.set_ylabel('Average Trading Return (%)')
    ax1.set_title('Strategy Comparison: Average Trading Period Returns (Ranked)')
    ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax1.grid(axis='y', alpha=0.3)

    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax1.annotate(f'{height:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3 if height >= 0 else -10),
                    textcoords="offset points",
                    ha='center', va='bottom' if height >= 0 else 'top', fontsize=8)

    # Chart 2: Return vs Success Rate scatter
    ax2 = axes[1]
    scatter = ax2.scatter(summary_df['Trade Success'], summary_df['Avg Trade Return'],
                         s=summary_df['Avg Trades'] * 3, c=summary_df['Pos %'],
                         cmap='RdYlGn', alpha=0.7, edgecolors='black')

    # Add labels
    for _, row in summary_df.iterrows():
        ax2.annotate(row['Strategy'],
                    (row['Trade Success'], row['Avg Trade Return']),
                    xytext=(5, 5), textcoords='offset points', fontsize=7)

    ax2.set_xlabel('Trading Success Rate (%)')
    ax2.set_ylabel('Average Trading Return (%)')
    ax2.set_title('Return vs Success Rate (bubble size = avg trades, color = % positive periods)')
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax2.grid(alpha=0.3)

    cbar = plt.colorbar(scatter, ax=ax2)
    cbar.set_label('% Positive Periods')

    plt.tight_layout()
    plt.savefig('all_strategies_comparison.png', dpi=150, bbox_inches='tight')
    print("\n\nChart saved to all_strategies_comparison.png")

    # Save to CSV
    summary_df.to_csv('all_strategies_summary.csv', index=False)
    print("Summary saved to all_strategies_summary.csv")

    # Print top 5
    print("\n" + "="*80)
    print("TOP 5 STRATEGIES")
    print("="*80)
    for rank, (_, row) in enumerate(summary_df.head(5).iterrows(), 1):
        print(f"\n#{rank}: {row['Strategy']}")
        print(f"    Average Trading Return: {row['Avg Trade Return']:.2f}%")
        print(f"    Positive Periods: {row['Positive Periods']} ({row['Pos %']:.0f}%)")
        print(f"    Average Trades: {row['Avg Trades']:.0f}")


if __name__ == "__main__":
    main()
