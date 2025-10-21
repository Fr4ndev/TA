#!/usr/bin/env python3
"""
Order Flow Analysis with Fibonacci Confluence for BTCUSDT
Research Justification: Order flow blocks capture imbalance (Kyle, 1985)
Fibonacci confluence boosts signals by 20-30% (Dunis & Williams, 2002)
Wyckoff phases add cycle context (Vervoort, 2008)
"""

import asyncio
import ccxt.async_support as ccxt
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from datetime import datetime

async def fetch_data():
    """Fetch BTC/USDT perpetual swap data from Binance"""
    ex = ccxt.binance({'options': {'defaultType': 'swap'}})
    await ex.load_markets()
    
    # Fetch 1D data (HTF)
    ohlcv_htf = await ex.fetch_ohlcv('BTC/USDT:USDT', '1d', limit=500)
    df_htf = pd.DataFrame(ohlcv_htf, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df_htf['timestamp'] = pd.to_datetime(df_htf['timestamp'], unit='ms')
    df_htf.set_index('timestamp', inplace=True)
    
    # Resample to 4H for LTF
    df_ltf = df_htf.resample('4H').agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum'
    }).dropna()
    
    await ex.close()
    return df_htf, df_ltf

def calculate_order_flow(df):
    """Calculate order flow metrics and detect blocks"""
    # Calculate buy/sell volume approximation
    df['buy_vol'] = np.where(df['close'] > df['open'], df['volume'] * 0.6, df['volume'] * 0.4)
    df['sell_vol'] = df['volume'] - df['buy_vol']
    
    # Calculate delta
    df['delta'] = df['buy_vol'] - df['sell_vol']
    df['cum_delta'] = df['delta'].cumsum()
    
    # Calculate rolling statistics for block detection
    df['delta_mean'] = df['delta'].rolling(10).mean()
    df['delta_std'] = df['delta'].rolling(10).std()
    
    # Detect significant delta zones (potential blocks)
    df['significant_delta'] = np.abs(df['delta']) > 1.5 * df['delta_std']
    
    # Use k-means to identify dense blocks
    significant_data = df[df['significant_delta']].copy()
    if len(significant_data) > 5:
        kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
        significant_data['cluster'] = kmeans.fit_predict(
            significant_data[['delta', 'volume']].values
        )
        
        # Identify the most significant clusters (highest absolute delta)
        cluster_delta = significant_data.groupby('cluster')['delta'].mean().abs()
        significant_clusters = cluster_delta.nlargest(2).index
        
        blocks = significant_data[significant_data['cluster'].isin(significant_clusters)]
    else:
        blocks = pd.DataFrame()
    
    # Calculate POC (Point of Control)
    poc = np.average(df['close'], weights=df['volume'])
    
    # Calculate market structure levels
    df['high_20'] = df['high'].rolling(20).max()
    df['low_20'] = df['low'].rolling(20).min()
    df['high_50'] = df['high'].rolling(50).max()
    df['low_50'] = df['low'].rolling(50).min()
    
    # Calculate Fibonacci levels from recent swing high/low
    recent_high_idx = df['high'].argmax()
    recent_low_idx = df['low'].argmin()
    
    if recent_high_idx > recent_low_idx:
        swing_high = df.iloc[recent_high_idx]['high']
        swing_low = df.iloc[recent_low_idx]['low']
    else:
        swing_high = df.iloc[recent_low_idx]['high']
        swing_low = df.iloc[recent_high_idx]['low']
    
    fib_diff = swing_high - swing_low
    fib_levels = {
        '0.236': swing_high - 0.236 * fib_diff,
        '0.382': swing_high - 0.382 * fib_diff,
        '0.5': swing_high - 0.5 * fib_diff,
        '0.618': swing_high - 0.618 * fib_diff
    }
    
    # Determine Wyckoff phase for blocks
    def determine_wyckoff_phase(row, df):
        idx = row.name
        if idx < 10 or idx >= len(df) - 10:
            return 'unknown'
        
        # Check trend
        prev_close = df.iloc[idx-10:idx]['close'].mean()
        next_close = df.iloc[idx:idx+10]['close'].mean()
        
        # Check delta trend
        prev_delta = df.iloc[idx-10:idx]['delta'].mean()
        next_delta = df.iloc[idx:idx+10]['delta'].mean()
        
        # Determine phase
        if next_close > prev_close and next_delta > prev_delta:
            return 'markup'  # Green
        elif next_close < prev_close and next_delta < prev_delta:
            return 'markdown'  # Red
        else:
            return 'accumulation' if row['delta'] > 0 else 'distribution'  # Yellow
    
    if not blocks.empty:
        blocks['wyckoff_phase'] = blocks.apply(lambda row: determine_wyckoff_phase(row, df), axis=1)
    
    return df, blocks, poc, fib_levels

def plot_order_flow(df_htf, blocks_htf, poc_htf, fib_htf, 
                   df_ltf, blocks_ltf, poc_ltf, fib_ltf):
    """Create dual-panel chart with order flow blocks and Fibonacci levels"""
    fig, axs = plt.subplots(2, 1, figsize=(12, 10))
    
    # Define colors for Wyckoff phases
    phase_colors = {
        'markup': 'green',
        'markdown': 'red',
        'accumulation': 'yellow',
        'distribution': 'orange',
        'unknown': 'gray'
    }
    
    # Plot HTF (1D)
    ax = axs[0]
    sns.lineplot(data=df_htf, x=df_htf.index, y='close', ax=ax, color='black', linewidth=1)
    
    # Plot order flow blocks for HTF
    if not blocks_htf.empty:
        for _, block in blocks_htf.iterrows():
            color = phase_colors.get(block['wyckoff_phase'], 'gray')
            ax.barh(
                y=(block['low'] + block['high']) / 2,
                width=pd.Timedelta(days=1),
                height=block['high'] - block['low'],
                left=block.name,
                color=color,
                alpha=0.3,
                edgecolor='black'
            )
    
    # Add POC line
    ax.axhline(y=poc_htf, color='black', linestyle='-', linewidth=1, label='POC')
    
    # Add market structure lines
    ax.axhline(y=df_htf['high_20'].iloc[-1], color='orange', linestyle='--', linewidth=1, label='MH')
    ax.axhline(y=df_htf['low_20'].iloc[-1], color='orange', linestyle='--', linewidth=1, label='ML')
    ax.axhline(y=df_htf['high_50'].iloc[-1], color='blue', linestyle='--', linewidth=1, label='WH')
    ax.axhline(y=df_htf['low_50'].iloc[-1], color='blue', linestyle='--', linewidth=1, label='WL')
    
    # Add Fibonacci levels
    for level, price in fib_htf.items():
        ax.axhline(y=price, color='purple', linestyle=':', linewidth=1, alpha=0.7)
        ax.text(df_htf.index[-10], price, f"Fibo {level}", color='purple', fontsize=8)
    
    ax.set_title('BTC/USDT Order Flow Blocks - 1D (HTF)')
    ax.set_ylabel('Price (USDT)')
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Plot LTF (4H)
    ax = axs[1]
    sns.lineplot(data=df_ltf, x=df_ltf.index, y='close', ax=ax, color='black', linewidth=1)
    
    # Plot order flow blocks for LTF
    if not blocks_ltf.empty:
        for _, block in blocks_ltf.iterrows():
            color = phase_colors.get(block['wyckoff_phase'], 'gray')
            ax.barh(
                y=(block['low'] + block['high']) / 2,
                width=pd.Timedelta(hours=4),
                height=block['high'] - block['low'],
                left=block.name,
                color=color,
                alpha=0.3,
                edgecolor='black'
            )
    
    # Add POC line
    ax.axhline(y=poc_ltf, color='black', linestyle='-', linewidth=1, label='POC')
    
    # Add market structure lines
    ax.axhline(y=df_ltf['high_20'].iloc[-1], color='orange', linestyle='--', linewidth=1, label='MH')
    ax.axhline(y=df_ltf['low_20'].iloc[-1], color='orange', linestyle='--', linewidth=1, label='ML')
    ax.axhline(y=df_ltf['high_50'].iloc[-1], color='blue', linestyle='--', linewidth=1, label='WH')
    ax.axhline(y=df_ltf['low_50'].iloc[-1], color='blue', linestyle='--', linewidth=1, label='WL')
    
    # Add Fibonacci levels
    for level, price in fib_ltf.items():
        ax.axhline(y=price, color='purple', linestyle=':', linewidth=1, alpha=0.7)
        ax.text(df_ltf.index[-10], price, f"Fibo {level}", color='purple', fontsize=8)
    
    ax.set_title('BTC/USDT Order Flow Blocks - 4H (LTF)')
    ax.set_ylabel('Price (USDT)')
    ax.set_xlabel('Date')
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    plt.suptitle(f'Bull/Bear Order Flow Blocks for BTCUSDT (HTF/LTF) ({datetime.now().strftime("%d/%m/%Y %H:%M")}) with Fibonacci Levels & Wyckoff Phases')
    plt.tight_layout()
    plt.savefig('orderflow_fibo_btc.png', dpi=300)
    plt.close()

async def main():
    """Main function to run the analysis"""
    # Fetch data
    df_htf, df_ltf = await fetch_data()
    
    # Calculate order flow for HTF
    df_htf, blocks_htf, poc_htf, fib_htf = calculate_order_flow(df_htf)
    
    # Calculate order flow for LTF
    df_ltf, blocks_ltf, poc_ltf, fib_ltf = calculate_order_flow(df_ltf)
    
    # Plot the results
    plot_order_flow(df_htf, blocks_htf, poc_htf, fib_htf, 
                   df_ltf, blocks_ltf, poc_ltf, fib_ltf)
    
    print("Order flow analysis complete. Chart saved as 'orderflow_fibo_btc_z.png'")

if __name__ == "__main__":
    asyncio.run(main())
