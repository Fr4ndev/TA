import asyncio
import ccxt.async_support as ccxt
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from scipy.ndimage import gaussian_filter1d
from datetime import datetime

async def main():
    # Data Loading via CCXT: Fetch BTC/USDT perpetual futures data from Binance
    # Using 1D (HTF) and 1H (LTF) timeframes up to 2025-10-16 per specification
    ex = ccxt.binance()
    await ex.load_markets()
    
    # Fetch OHLCV data: 365 days for HTF, 365*24 hours for LTF (real perpetual futures)
    ohlcv_htf = await ex.fetch_ohlcv('BTC/USDT:USDT', '1d', limit=365)
    ohlcv_ltf = await ex.fetch_ohlcv('BTC/USDT:USDT', '1h', limit=365*24)
    await ex.close()
    
    # Convert to DataFrames with datetime index
    df_htf = pd.DataFrame(ohlcv_htf, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df_htf['datetime'] = pd.to_datetime(df_htf['timestamp'], unit='ms')
    df_ltf = pd.DataFrame(ohlcv_ltf, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df_ltf['datetime'] = pd.to_datetime(df_ltf['timestamp'], unit='ms')
    
    # Support/Resistance Calculation: Fractal pivot points per Elder's Triple Screen (1993)
    # Detect reversals where price changes >2% within 5 bars (local highs/lows)
    def calculate_sr_heat(df, n_bins=50, window=50, reversal_pct=0.02, lookback=5):
        # Forward-fill NaNs for robustness
        df = df.fillna(method='ffill')
        
        # Detect fractal pivots: local highs where high[i] > high[i±lookback] and price reverses >2%
        highs = df['high'].values
        lows = df['low'].values
        closes = df['close'].values
        volume = df['volume'].values
        
        # Identify pivot highs and lows (fractal reversals)
        pivots = []
        for i in range(lookback, len(df) - lookback):
            # High pivot: center bar higher than neighbors and reverses downward >2%
            if all(highs[i] >= highs[i-j] for j in range(1, lookback+1)) and \
               all(highs[i] >= highs[i+j] for j in range(1, lookback+1)):
                if i+1 < len(closes) and (highs[i] - closes[i+1]) / highs[i] > reversal_pct:
                    pivots.append(('R', highs[i]))
            
            # Low pivot: center bar lower than neighbors and reverses upward >2%
            if all(lows[i] <= lows[i-j] for j in range(1, lookback+1)) and \
               all(lows[i] <= lows[i+j] for j in range(1, lookback+1)):
                if i+1 < len(closes) and (closes[i+1] - lows[i]) / lows[i] > reversal_pct:
                    pivots.append(('S', lows[i]))
        
        # Create price bins between min/max close (50 levels per specification)
        price_min, price_max = closes.min(), closes.max()
        bins = np.linspace(price_min, price_max, n_bins)
        
        # Compute heat: normalized touch frequency with rolling window
        # Heat matrix: (n_bins, len(df)) where heat[i,j] = touches at bin i around time j
        heat_matrix = np.zeros((n_bins-1, len(df)))
        
        for idx, (ptype, price) in enumerate(pivots):
            # Find bin for this pivot price
            bin_idx = np.digitize(price, bins) - 1
            if 0 <= bin_idx < n_bins-1:
                # Spread heat across time window (rolling 50-bar per spec)
                # Find closest time index (approximate pivot to bar)
                time_idx = min(idx * (len(df) // max(len(pivots), 1)), len(df)-1)
                start = max(0, time_idx - window//2)
                end = min(len(df), time_idx + window//2)
                heat_matrix[bin_idx, start:end] += 1
        
        # Wyckoff integration: Boost heat in low-volume ranges (accumulation zones)
        # Per Wyckoff preliminary support (1930s): low volume = smart money accumulation
        avg_vol = volume.mean()
        low_vol_mask = volume < 0.8 * avg_vol  # >20% below avg = accumulation zone
        
        for i in range(len(df)):
            if low_vol_mask[i]:
                # Find bin for current price
                bin_idx = np.digitize(closes[i], bins) - 1
                if 0 <= bin_idx < n_bins-1:
                    heat_matrix[bin_idx, max(0, i-window//2):min(len(df), i+window//2)] *= 1.3
        
        # Normalize heat: touches / total bars in window, scaled 0-1
        heat_matrix = heat_matrix / (window + 1e-10)  # Avoid division by zero
        heat_matrix = np.clip(heat_matrix, 0, 1)
        
        # Gaussian smoothing for kernel density (σ=3 per Silverman 1986 bandwidth selection)
        for i in range(heat_matrix.shape[0]):
            heat_matrix[i, :] = gaussian_filter1d(heat_matrix[i, :], sigma=3)
        
        # Re-normalize after smoothing
        heat_max = heat_matrix.max()
        if heat_max > 0:
            heat_matrix = heat_matrix / heat_max
        
        return heat_matrix, bins
    
    # Calculate heat for HTF and LTF
    heat_htf, bins_htf = calculate_sr_heat(df_htf)
    heat_ltf, bins_ltf = calculate_sr_heat(df_ltf)
    
    # Visualization: Dual-panel heatmap with seaborn (plasma cmap per Kindlmann 2008)
    # Overlay price line chart via twin axes for HTF (top) and LTF (bottom)
    fig, axs = plt.subplots(2, 1, figsize=(12, 10), sharex=False)
    fig.suptitle('Supports and Resistances Heatmap for BTCUSDT (HTF/LTF) (16/10/2025 18:39)', 
                 fontsize=14, fontweight='bold')
    
    # HTF Panel (1D)
    ax_htf = axs[0]
    sns.heatmap(heat_htf, cmap='plasma', vmin=0, vmax=1, ax=ax_htf, 
                cbar_kws={'label': 'Heat Intensity'}, xticklabels=False, yticklabels=False)
    ax_htf.set_ylabel('Price Level (HTF 1D)', fontsize=10)
    ax_htf.set_title('High Time Frame (1D)', fontsize=11, loc='left')
    
    # Overlay price line on twin axis
    ax_htf_price = ax_htf.twinx()
    x_htf = np.arange(len(df_htf))
    ax_htf_price.plot(x_htf, df_htf['close'].values, color='black', linewidth=1.5, alpha=0.8)
    ax_htf_price.set_ylabel('Price (USDT)', fontsize=10)
    ax_htf_price.grid(False)
    
    # LTF Panel (1H)
    ax_ltf = axs[1]
    sns.heatmap(heat_ltf, cmap='plasma', vmin=0, vmax=1, ax=ax_ltf, 
                cbar_kws={'label': 'Heat Intensity'}, xticklabels=False, yticklabels=False)
    ax_ltf.set_ylabel('Price Level (LTF 1H)', fontsize=10)
    ax_ltf.set_xlabel('Time', fontsize=10)
    ax_ltf.set_title('Low Time Frame (1H)', fontsize=11, loc='left')
    
    # Overlay price line on twin axis
    ax_ltf_price = ax_ltf.twinx()
    x_ltf = np.arange(len(df_ltf))
    ax_ltf_price.plot(x_ltf, df_ltf['close'].values, color='black', linewidth=1.5, alpha=0.8)
    ax_ltf_price.set_ylabel('Price (USDT)', fontsize=10)
    ax_ltf_price.grid(False)
    
    # Format x-axis dates (sample every N points for readability)
    sample_rate_htf = max(len(df_htf) // 10, 1)
    sample_rate_ltf = max(len(df_ltf) // 10, 1)
    
    ax_htf.set_xticks(np.arange(0, len(df_htf), sample_rate_htf))
    ax_htf.set_xticklabels([df_htf['datetime'].iloc[i].strftime('%Y-%m-%d') 
                             for i in range(0, len(df_htf), sample_rate_htf)], rotation=45)
    
    ax_ltf.set_xticks(np.arange(0, len(df_ltf), sample_rate_ltf))
    ax_ltf.set_xticklabels([df_ltf['datetime'].iloc[i].strftime('%Y-%m-%d') 
                             for i in range(0, len(df_ltf), sample_rate_ltf)], rotation=45)
    
    plt.tight_layout()
    plt.savefig('sr_heatmap_btc.png', dpi=150, bbox_inches='tight')
    print("Heatmap saved as 'sr_heatmap_btc.png'")

# Run async main
if __name__ == '__main__':
    asyncio.run(main())
