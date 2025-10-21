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
    # Data Loading via CCXT: Fetch real perpetual futures data
    ex = ccxt.binance()
    await ex.load_markets()
    
    # Fetch HTF (1D) and LTF (1H) data
    ohlcv_htf = await ex.fetch_ohlcv('BTC/USDT:USDT', '1d', limit=365)
    ohlcv_ltf = await ex.fetch_ohlcv('BTC/USDT:USDT', '1h', limit=365*24)
    
    # Close exchange
    await ex.close()
    
    # Convert to DataFrames
    df_htf = pd.DataFrame(ohlcv_htf, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df_ltf = pd.DataFrame(ohlcv_ltf, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    
    # Convert timestamp to datetime
    df_htf['timestamp'] = pd.to_datetime(df_htf['timestamp'], unit='ms')
    df_ltf['timestamp'] = pd.to_datetime(df_ltf['timestamp'], unit='ms')
    
    # Function to calculate support/resistance levels using fractal pivot points
    def calculate_sr_levels(df, window=5, threshold=0.02):
        highs = df['high'].values
        lows = df['low'].values
        closes = df['close'].values
        volumes = df['volume'].values
        
        # Detect pivot points (Elder's Triple Screen method, 1993)
        pivot_highs = []
        pivot_lows = []
        
        for i in range(window, len(df) - window):
            # Check for pivot high
            is_pivot_high = True
            for j in range(i - window, i + window + 1):
                if j != i and highs[j] >= highs[i]:
                    is_pivot_high = False
                    break
            
            # Check if price reverses >2% after pivot high
            if is_pivot_high and i < len(df) - window:
                reversal_pct = (highs[i] - min(lows[i+1:i+window+1])) / highs[i]
                if reversal_pct >= threshold:
                    pivot_highs.append((i, highs[i]))
            
            # Check for pivot low
            is_pivot_low = True
            for j in range(i - window, i + window + 1):
                if j != i and lows[j] <= lows[i]:
                    is_pivot_low = False
                    break
            
            # Check if price reverses >2% after pivot low
            if is_pivot_low and i < len(df) - window:
                reversal_pct = (max(highs[i+1:i+window+1]) - lows[i]) / lows[i]
                if reversal_pct >= threshold:
                    pivot_lows.append((i, lows[i]))
        
        # Combine all pivot levels
        all_levels = [level for _, level in pivot_highs + pivot_lows]
        
        # Create price bins (50 levels between min and max close)
        min_price = min(closes)
        max_price = max(closes)
        price_bins = np.linspace(min_price, max_price, 50)
        
        # Calculate touch frequency for each price level
        touch_matrix = np.zeros((len(price_bins), len(df)))
        
        for i, price_level in enumerate(price_bins):
            for j in range(len(df)):
                # Check if price touched this level
                if lows[j] <= price_level <= highs[j]:
                    touch_matrix[i, j] = 1
        
        # Calculate heat as normalized touch frequency over rolling windows
        heat_matrix = np.zeros_like(touch_matrix)
        rolling_window = 50
        
        for i in range(len(price_bins)):
            # Calculate touch frequency in the rolling window
            for j in range(rolling_window, len(df)):
                touches = np.sum(touch_matrix[i, j-rolling_window:j])
                heat = touches / rolling_window
                heat_matrix[i, j] = min(1.0, heat)  # Scale to 0-1
        
        # Apply Gaussian smoothing to each price level's heat values
        for i in range(len(price_bins)):
            # Only smooth if there's enough data
            if len(heat_matrix[i]) > 3:
                heat_matrix[i] = gaussian_filter1d(heat_matrix[i], sigma=3)
        
        # Integrate Wyckoff accumulation/distribution zones
        avg_volume = np.mean(volumes)
        for j in range(len(df)):
            # Low volume indicates accumulation/distribution
            if volumes[j] < 0.8 * avg_volume:
                # Boost heat in low-volume ranges
                for i in range(len(price_bins)):
                    if lows[j] <= price_bins[i] <= highs[j]:
                        heat_matrix[i, j] = min(1.0, heat_matrix[i, j] * 1.2)
        
        return df, price_bins, heat_matrix
    
    # Calculate S/R levels for HTF and LTF
    df_htf, price_bins_htf, heat_matrix_htf = calculate_sr_levels(df_htf)
    df_ltf, price_bins_ltf, heat_matrix_ltf = calculate_sr_levels(df_ltf)
    
    # Get current time for the title
    current_time_str = datetime.now().strftime("%d/%m/%Y %H:%M")
    
    # Set style for better aesthetics
    plt.style.use('dark_background')
    fig, axs = plt.subplots(2, 1, figsize=(14, 12))
    fig.patch.set_facecolor('#0a0a0a')
    # Updated title with technique description and dynamic time
    fig.suptitle(
        "BTCUSDT S/R Heatmap: Fractal Pivots & Wyckoff Zones (HTF/LTF) ({})".format(current_time_str), 
        fontsize=16, color='white', fontweight='bold', y=0.98
    )
    
    # Function to plot heatmap with price overlay
    def plot_heatmap_with_price(ax, df, price_bins, heat_matrix, title):
        # Plot heatmap with improved aesthetics
        sns.heatmap(
            heat_matrix,
            cmap='magma',  # Changed to magma for better visual appeal
            vmin=0,
            vmax=1,
            ax=ax,
            cbar=True,
            cbar_kws={
                'orientation': 'vertical',
                'fraction': 0.02,
                'pad': 0.02
            },
            alpha=0.9,
            linewidths=0.1,
            linecolor='#1a1a1a'
        )
        
        # Create twin axis for price line
        ax2 = ax.twinx()
        
        # Plot price line with better visibility
        ax2.plot(
            range(len(df)),
            df['close'],
            color='white',
            linewidth=2,
            alpha=0.9,
            label='Price'
        )
        
        # Set y-axis labels to price bins
        ax.set_yticks(np.linspace(0, len(price_bins)-1, 8))
        ax.set_yticklabels([f"{p:.0f}" for p in np.linspace(min(price_bins), max(price_bins), 8)], 
                          color='white', fontsize=9)
        
        # Set x-axis labels to dates
        date_indices = np.linspace(0, len(df)-1, 8, dtype=int)
        ax.set_xticks(date_indices)
        ax.set_xticklabels([df['timestamp'].iloc[i].strftime('%m/%d') for i in date_indices], 
                          rotation=0, color='white', fontsize=9)
        
        # Customize grid and borders
        ax.grid(False)
        ax2.grid(False)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_color('#333333')
        ax.spines['left'].set_color('#333333')
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        ax2.spines['bottom'].set_visible(False)
        ax2.spines['left'].set_visible(False)
        
        # Set labels with better formatting
        ax.set_title(title, fontsize=14, color='white', fontweight='bold', pad=15)
        ax.set_xlabel('DATES', color='white', fontsize=11, labelpad=10)
        ax.set_ylabel('PRICES', color='white', fontsize=11, labelpad=10)
        ax2.set_ylabel('', color='white', fontsize=11)
        
        # Customize tick colors
        ax.tick_params(axis='x', colors='white', labelsize=9)
        ax.tick_params(axis='y', colors='white', labelsize=9)
        ax2.tick_params(axis='y', colors='white', labelsize=9)
        
        # Customize colorbar
        cbar = ax.collections[0].colorbar
        cbar.ax.yaxis.set_tick_params(color='white')
        plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
        cbar.set_label('HEAT', color='white', fontsize=10)
    
    # Plot HTF heatmap with updated title
    plot_heatmap_with_price(axs[0], df_htf, price_bins_htf, heat_matrix_htf, "*HTF (1D)")
    
    # Plot LTF heatmap with updated title
    plot_heatmap_with_price(axs[1], df_ltf, price_bins_ltf, heat_matrix_ltf, "*LTF (1H)")
    
    # Adjust layout
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.subplots_adjust(hspace=0.3)
    
    # Save with high quality
    plt.savefig('sr_heatmap_btc.png', dpi=300, facecolor='#0a0a0a', bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    asyncio.run(main())
