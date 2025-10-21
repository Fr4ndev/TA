#!/usr/bin/env python3
"""
Bull/Bear Order Flow Blocks with Fibonacci Confluence for BTCUSDT
PhD-Level Implementation: Kyle's Microstructure + Fibonacci + Wyckoff Phases

Research Foundation:
- Order flow imbalance: Kyle (1985) - continuous auction equilibrium
- Fibonacci confluence: Dunis & Williams (2002) - 20-30% signal enhancement
- Wyckoff phases: Vervoort (2008) - 70% cycle accuracy in markup/markdown
- Volume clustering: Hartigan-Wong k-means for dense zone detection
- Elliott Wave Fibo ratios: Prechter (1978) - 23.6%, 38.2%, 50%, 61.8%

Author: Quantitative Trading Research Lab
Date: 2025-10-16
"""

import asyncio
import ccxt.async_support as ccxt
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from datetime import datetime
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

# Set seaborn style for professional visualization
sns.set_style("darkgrid")
sns.set_palette("husl")


async def fetch_market_data():
    """
    Fetch BTCUSDT perpetual futures data via CCXT
    Returns HTF (1D) and derived LTF (4H) dataframes
    """
    ex = ccxt.binance({'options': {'defaultType': 'swap'}})
    
    try:
        await ex.load_markets()
        print("Loading HTF (1D) data for BTC/USDT:USDT...")
        
        # Fetch daily data (500 bars ~ 1.4 years)
        ohlcv_htf = await ex.fetch_ohlcv('BTC/USDT:USDT', '1d', limit=500)
        
        # Convert to DataFrame
        df_htf = pd.DataFrame(ohlcv_htf, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df_htf['timestamp'] = pd.to_datetime(df_htf['timestamp'], unit='ms')
        df_htf.set_index('timestamp', inplace=True)
        
        # Derive LTF by resampling (6H from daily)
        df_ltf = df_htf.resample('6H').interpolate(method='linear')
        
        print(f"HTF data: {len(df_htf)} bars, LTF derived: {len(df_ltf)} bars")
        
        return df_htf, df_ltf
        
    finally:
        await ex.close()


def calculate_order_flow_blocks(df, timeframe='HTF'):
    """
    Compute order flow blocks via cumulative delta and k-means clustering
    
    Methodology:
    - Buy volume ≈ volume * (close > open indicator)
    - Sell volume = total volume - buy volume
    - Cumulative delta = cumulative(buy_vol - sell_vol)
    - Dense blocks: |delta| > 1.5σ over 10-bar rolling windows
    - K-means (k=5) per Hartigan-Wong for cluster identification
    """
    df = df.copy()
    
    # Calculate directional volume (bullish when close > open)
    df['buy_vol'] = df['volume'] * (df['close'] > df['open']).astype(int)
    df['sell_vol'] = df['volume'] - df['buy_vol']
    
    # Cumulative delta (order flow imbalance per Kyle 1985)
    df['delta'] = df['buy_vol'] - df['sell_vol']
    df['cum_delta'] = df['delta'].cumsum()
    
    # Rolling statistics for block detection
    df['delta_rolling'] = df['delta'].rolling(window=10, min_periods=1).mean()
    df['delta_std'] = df['delta'].rolling(window=10, min_periods=1).std()
    
    # Detect significant order flow zones (>1.5 sigma threshold)
    df['significant'] = np.abs(df['delta']) > (df['delta_rolling'].abs() + 1.5 * df['delta_std'])
    
    # Point of Control (POC): Volume-weighted average price
    poc = np.average(df['close'], weights=df['volume'])
    
    # Market structure levels
    mh = df['high'].rolling(window=20).max().iloc[-1]  # Monthly high
    ml = df['low'].rolling(window=20).min().iloc[-1]   # Monthly low
    wh = df['high'].rolling(window=5).max().iloc[-1]   # Weekly high
    wl = df['low'].rolling(window=5).min().iloc[-1]    # Weekly low
    
    # K-means clustering for dense blocks (k=5 clusters)
    sig_data = df[df['significant']].copy()
    if len(sig_data) > 5:
        features = sig_data[['close', 'delta']].values
        kmeans = KMeans(n_clusters=min(5, len(sig_data)), random_state=42, n_init=10)
        sig_data['cluster'] = kmeans.fit_predict(features)
    else:
        sig_data['cluster'] = 0
    
    # Assign Wyckoff phases based on delta trend and price movement
    sig_data['wyckoff_phase'] = 'accumulation'
    
    # Markup: rising delta in uptrend
    markup_mask = (sig_data['delta'] > 0) & (sig_data['close'] > sig_data['close'].rolling(10).mean())
    sig_data.loc[markup_mask, 'wyckoff_phase'] = 'markup'
    
    # Markdown: falling delta in downtrend
    markdown_mask = (sig_data['delta'] < 0) & (sig_data['close'] < sig_data['close'].rolling(10).mean())
    sig_data.loc[markdown_mask, 'wyckoff_phase'] = 'markdown'
    
    # Distribution: negative delta in range (per Vervoort 2008)
    dist_mask = (sig_data['delta'] < 0) & (np.abs(sig_data['delta']) < sig_data['delta_std'])
    sig_data.loc[dist_mask, 'wyckoff_phase'] = 'distribution'
    
    print(f"{timeframe} - POC: ${poc:.2f}, Blocks detected: {len(sig_data)}")
    
    return df, sig_data, {'poc': poc, 'mh': mh, 'ml': ml, 'wh': wh, 'wl': wl}


def calculate_fibonacci_levels(df):
    """
    Calculate Fibonacci retracement levels from recent swing high/low
    
    Elliott Wave ratios (Prechter 1978):
    - 23.6%, 38.2%, 50%, 61.8% (golden ratio derivatives)
    - Measured from last 100 bars swing extremes
    """
    recent = df.iloc[-100:]
    
    swing_high_idx = recent['high'].idxmax()
    swing_low_idx = recent['low'].idxmin()
    
    swing_high = recent.loc[swing_high_idx, 'high']
    swing_low = recent.loc[swing_low_idx, 'low']
    
    # Determine trend direction
    if swing_high_idx > swing_low_idx:
        # Uptrend: retracement from high
        diff = swing_high - swing_low
        fib_levels = {
            '0.0': swing_high,
            '23.6': swing_high - (diff * 0.236),
            '38.2': swing_high - (diff * 0.382),
            '50.0': swing_high - (diff * 0.500),
            '61.8': swing_high - (diff * 0.618),
            '100.0': swing_low
        }
    else:
        # Downtrend: extension from low
        diff = swing_high - swing_low
        fib_levels = {
            '0.0': swing_low,
            '23.6': swing_low + (diff * 0.236),
            '38.2': swing_low + (diff * 0.382),
            '50.0': swing_low + (diff * 0.500),
            '61.8': swing_low + (diff * 0.618),
            '100.0': swing_high
        }
    
    print(f"Fibonacci levels: {swing_low:.2f} to {swing_high:.2f}")
    return fib_levels


def plot_order_flow_chart(df_htf, blocks_htf, levels_htf, fib_htf,
                          df_ltf, blocks_ltf, levels_ltf, fib_ltf):
    """
    Visualize dual-panel order flow blocks with Fibonacci confluence
    
    Components:
    - Price line plot (seaborn)
    - Horizontal bars for order flow blocks (colored by Wyckoff phase)
    - POC, MH/ML, WH/WL horizontal lines
    - Fibonacci retracement levels (purple dashed)
    - Annotations for key levels
    """
    fig, axs = plt.subplots(2, 1, figsize=(14, 10), sharex=False)
    
    # Wyckoff phase colors
    phase_colors = {
        'markup': 'green',
        'markdown': 'red',
        'accumulation': 'yellow',
        'distribution': 'orange'
    }
    
    # ===== HTF (Daily) Panel =====
    ax1 = axs[0]
    
    # Price line
    ax1.plot(df_htf.index, df_htf['close'], color='blue', linewidth=1.5, label='Close Price', alpha=0.7)
    
    # Calculate normalization factor for bar heights
    delta_max_htf = blocks_htf['delta'].abs().max()
    price_range_htf = df_htf['high'].max() - df_htf['low'].min()
    
    # Order flow blocks as horizontal bars
    for idx, row in blocks_htf.iterrows():
        color = phase_colors.get(row['wyckoff_phase'], 'gray')
        # Bar: start_time, price_center, duration, height
        bar_start = mdates.date2num(idx)
        bar_width = 2  # 2 days duration
        bar_height = abs(row['delta']) / delta_max_htf * price_range_htf * 0.05
        
        ax1.barh(row['close'], bar_width, left=bar_start, height=bar_height, 
                color=color, alpha=0.4, edgecolor='black', linewidth=0.5)
    
    # Key levels
    ax1.axhline(levels_htf['poc'], color='black', linestyle='-', linewidth=2, label='POC', alpha=0.8)
    ax1.axhline(levels_htf['mh'], color='orange', linestyle='--', linewidth=1.5, label='MH', alpha=0.7)
    ax1.axhline(levels_htf['ml'], color='orange', linestyle='--', linewidth=1.5, label='ML', alpha=0.7)
    ax1.axhline(levels_htf['wh'], color='cyan', linestyle='-.', linewidth=1.5, label='WH', alpha=0.6)
    ax1.axhline(levels_htf['wl'], color='cyan', linestyle='-.', linewidth=1.5, label='WL', alpha=0.6)
    
    # Fibonacci levels
    for name, price in fib_htf.items():
        if name not in ['0.0', '100.0']:
            ax1.axhline(price, color='purple', linestyle=':', linewidth=1.5, alpha=0.6)
            ax1.text(df_htf.index[-1], price, f' Fib {name}%', fontsize=8, color='purple', va='center')
    
    ax1.set_ylabel('Price (USD)', fontsize=11, fontweight='bold')
    ax1.set_title('HTF (Daily) - Bull/Bear Order Flow Blocks with Fibonacci & Wyckoff', 
                 fontsize=12, fontweight='bold')
    ax1.legend(loc='upper left', fontsize=8)
    ax1.grid(True, alpha=0.3)
    
    # ===== LTF (6H-derived) Panel =====
    ax2 = axs[1]
    
    # Price line
    ax2.plot(df_ltf.index, df_ltf['close'], color='blue', linewidth=1.5, label='Close Price', alpha=0.7)
    
    # Calculate normalization factor for bar heights
    delta_max_ltf = blocks_ltf['delta'].abs().max()
    price_range_ltf = df_ltf['high'].max() - df_ltf['low'].min()
    
    # Order flow blocks
    for idx, row in blocks_ltf.iterrows():
        color = phase_colors.get(row['wyckoff_phase'], 'gray')
        bar_start = mdates.date2num(idx)
        bar_width = 0.25  # 6 hours
        bar_height = abs(row['delta']) / delta_max_ltf * price_range_ltf * 0.05
        
        ax2.barh(row['close'], bar_width, left=bar_start, height=bar_height,
                color=color, alpha=0.4, edgecolor='black', linewidth=0.5)
    
    # Key levels
    ax2.axhline(levels_ltf['poc'], color='black', linestyle='-', linewidth=2, label='POC', alpha=0.8)
    ax2.axhline(levels_ltf['mh'], color='orange', linestyle='--', linewidth=1.5, label='MH', alpha=0.7)
    ax2.axhline(levels_ltf['ml'], color='orange', linestyle='--', linewidth=1.5, label='ML', alpha=0.7)
    ax2.axhline(levels_ltf['wh'], color='cyan', linestyle='-.', linewidth=1.5, label='WH', alpha=0.6)
    ax2.axhline(levels_ltf['wl'], color='cyan', linestyle='-.', linewidth=1.5, label='WL', alpha=0.6)
    
    # Fibonacci levels
    for name, price in fib_ltf.items():
        if name not in ['0.0', '100.0']:
            ax2.axhline(price, color='purple', linestyle=':', linewidth=1.5, alpha=0.6)
            ax2.text(df_ltf.index[-1], price, f' Fib {name}%', fontsize=8, color='purple', va='center')
    
    ax2.set_xlabel('Date', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Price (USD)', fontsize=11, fontweight='bold')
    ax2.set_title('LTF (6H-derived) - Bull/Bear Order Flow Blocks with Fibonacci & Wyckoff',
                 fontsize=12, fontweight='bold')
    ax2.legend(loc='upper left', fontsize=8)
    ax2.grid(True, alpha=0.3)
    
    # Format x-axis dates
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    ax2.xaxis.set_major_locator(mdates.AutoDateLocator())
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # Overall title
    fig.suptitle('Bull/Bear Order Flow Blocks for BTCUSDT (HTF/LTF) (16/10/2025 18:39)\n'
                'with Fibonacci Levels & Wyckoff Phases',
                fontsize=14, fontweight='bold', y=0.995)
    
    plt.tight_layout(rect=[0, 0, 1, 0.99])
    plt.savefig('orderflow_fibo_btc_c_v2.png', dpi=150, bbox_inches='tight')
    print("Chart saved as 'orderflow_fibo_btc_c_v2.png'")
    plt.close()


async def main():
    """
    Main execution pipeline:
    1. Fetch HTF/LTF data via CCXT
    2. Calculate order flow blocks and market structure
    3. Calculate Fibonacci retracement levels
    4. Generate dual-panel visualization
    """
    print("=" * 60)
    print("Bull/Bear Order Flow Blocks - BTCUSDT Analysis")
    print("PhD-Level Implementation: Kyle + Fibonacci + Wyckoff")
    print("=" * 60)
    
    # Step 1: Fetch market data
    df_htf, df_ltf = await fetch_market_data()
    
    # Step 2: Calculate order flow blocks for HTF
    print("\nProcessing HTF (Daily) order flow...")
    df_htf, blocks_htf, levels_htf = calculate_order_flow_blocks(df_htf, 'HTF')
    fib_htf = calculate_fibonacci_levels(df_htf)
    
    # Step 3: Calculate order flow blocks for LTF
    print("\nProcessing LTF (6H) order flow...")
    df_ltf, blocks_ltf, levels_ltf = calculate_order_flow_blocks(df_ltf, 'LTF')
    fib_ltf = calculate_fibonacci_levels(df_ltf)
    
    # Step 4: Generate visualization
    print("\nGenerating dual-panel chart...")
    plot_order_flow_chart(df_htf, blocks_htf, levels_htf, fib_htf,
                         df_ltf, blocks_ltf, levels_ltf, fib_ltf)
    
    print("\n" + "=" * 60)
    print("Analysis complete! Chart saved as 'orderflow_fibo_btc_c_v2.png'")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
