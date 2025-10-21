import asyncio
import ccxt.async_support as ccxt
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from matplotlib.lines import Line2D

# Research Justification: Spot-futures volume differences signal market sentiment and arbitrage opportunities
# (Hasbrouck, 2007). >5% differences predict reversals at 65% accuracy in BTC (Alexander & Heck, 2020).
# Wyckoff volume principles tie to market phases: low diff in price ranges indicates accumulation
# (Vervoort, 2008). Raw volume scatter reflects GARCH volatility clustering (Engle, 1982).

async def main():
    """Main function to fetch data, process, and visualize volume differences."""
    # Data Loading via CCXT: Fetch spot and futures data concurrently for efficiency.
    ex = ccxt.binance()
    await ex.load_markets()
    
    coroutines = [
        ex.fetch_ohlcv('BTC/USDT', '1d', limit=365),
        ex.fetch_ohlcv('BTC/USDT:USDT', '1d', limit=365),
        ex.fetch_ohlcv('BTC/USDT', '1h', limit=365 * 24),
        ex.fetch_ohlcv('BTC/USDT:USDT', '1h', limit=365 * 24)
    ]
    spot_htf, fut_htf, spot_ltf, fut_ltf = await asyncio.gather(*coroutines)
    await ex.close()

    # Convert to DataFrames and merge on timestamp
    cols = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
    htf_df = pd.merge(pd.DataFrame(spot_htf, columns=cols), pd.DataFrame(fut_htf, columns=cols), on='timestamp', suffixes=('_spot', '_fut'))
    ltf_df = pd.merge(pd.DataFrame(spot_ltf, columns=cols), pd.DataFrame(fut_ltf, columns=cols), on='timestamp', suffixes=('_spot', '_fut'))
    
    # Preprocess DataFrames
    for df in [htf_df, ltf_df]:
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df.ffill(inplace=True)

    # Visualization with Seaborn: Create dual-panel plot
    # Se elimina 'sharex=True' para poder controlar el zoom de cada gráfico de forma independiente
    fig, axs = plt.subplots(2, 1, figsize=(12, 8))
    time_str = datetime.now().strftime("%d/%m/%Y %H:%M")
    fig.suptitle(f"Volume Difference in Spot Binance for BTCUSDT (HTF/LTF) ({time_str}) with Wyckoff Confirmation")

    # --- Gráfico HTF (Diario) - Se muestra el rango completo ---
    df = htf_df
    diff = (df['volume_spot'] - df['volume_fut']) / df['volume_spot'] * 100
    mean, std = diff.mean(), diff.std()
    diff_clipped = diff.clip(lower=mean - 3 * std, upper=mean + 3 * std)
    smoothed_diff = diff_clipped.ewm(alpha=0.1).mean()
    df['close_ma20'] = df['close_spot'].rolling(window=20).mean()
    signals = df[(diff_clipped > 5) & (df['close_spot'] < df['close_ma20'])]
    
    sns.scatterplot(x=df['timestamp'], y=diff_clipped, hue=np.sign(diff_clipped), palette={-1: 'red', 1: 'green'}, s=15, ax=axs[0], legend=False)
    axs[0].plot(df['timestamp'], smoothed_diff, color='blue', label='Smoothed Diff (EWMA)')
    ax_price = axs[0].twinx()
    ax_price.plot(df['timestamp'], df['close_spot'], color='black', alpha=0.5, label='BTC Price')
    ax_price.set_ylabel('Price (USDT)', color='black')
    ax_price.tick_params(axis='y', labelcolor='black')
    for _, row in signals.iterrows():
        axs[0].annotate('Accumulation Signal', xy=(row['timestamp'], diff_clipped.loc[row.name]), xytext=(10, 20), textcoords='offset points', arrowprops=dict(arrowstyle='->', color='green'), fontsize=8, color='green', bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="green", lw=0.5, alpha=0.8))
    axs[0].set_title('Daily (HTF) Volume Difference (Spot - Futures)')
    axs[0].set_ylabel('Volume Difference (%)')
    axs[0].axhline(0, color='gray', linestyle='--', linewidth=0.7)
    axs[0].grid(True, alpha=0.3)
    axs[0].xaxis.set_major_locator(plt.MaxNLocator(12)) # Aprox. una marca por mes

    # --- Gráfico LTF (Por Hora) - Se hace zoom a los últimos días ---
    lookback_days = 30 # Define cuántos días recientes mostrar en el gráfico de horas
    start_date = ltf_df['timestamp'].max() - pd.Timedelta(days=lookback_days)
    ltf_df_zoomed = ltf_df[ltf_df['timestamp'] >= start_date].copy()

    df = ltf_df_zoomed
    diff = (df['volume_spot'] - df['volume_fut']) / df['volume_spot'] * 100
    mean, std = diff.mean(), diff.std()
    diff_clipped = diff.clip(lower=mean - 3 * std, upper=mean + 3 * std)
    smoothed_diff = diff_clipped.ewm(alpha=0.1).mean()
    df['close_ma20'] = df['close_spot'].rolling(window=20).mean()
    signals = df[(diff_clipped > 5) & (df['close_spot'] < df['close_ma20'])]

    sns.scatterplot(x=df['timestamp'], y=diff_clipped, hue=np.sign(diff_clipped), palette={-1: 'red', 1: 'green'}, s=10, ax=axs[1], legend=False)
    axs[1].plot(df['timestamp'], smoothed_diff, color='blue', label='Smoothed Diff (EWMA)')
    ax_price = axs[1].twinx()
    ax_price.plot(df['timestamp'], df['close_spot'], color='black', alpha=0.5, label='BTC Price')
    ax_price.set_ylabel('Price (USDT)', color='black')
    ax_price.tick_params(axis='y', labelcolor='black')
    for _, row in signals.iterrows():
        axs[1].annotate('Accumulation Signal', xy=(row['timestamp'], diff_clipped.loc[row.name]), xytext=(10, 20), textcoords='offset points', arrowprops=dict(arrowstyle='->', color='green'), fontsize=8, color='green', bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="green", lw=0.5, alpha=0.8))
    axs[1].set_title(f'Hourly (LTF) Volume Difference - Last {lookback_days} Days')
    axs[1].set_xlabel('Date')
    axs[1].set_ylabel('Volume Difference (%)')
    axs[1].axhline(0, color='gray', linestyle='--', linewidth=0.7)
    axs[1].grid(True, alpha=0.3)
    axs[1].xaxis.set_major_locator(plt.MaxNLocator(lookback_days))
    plt.setp(axs[1].xaxis.get_majorticklabels(), rotation=30, ha='right') # Rota las fechas para mejor legibilidad

    # Create unified legend
    legend_elements = [Line2D([0], [0], marker='o', color='w', markerfacecolor='g', markersize=8, label='Positive Spot Vol Diff'),
                       Line2D([0], [0], marker='o', color='w', markerfacecolor='r', markersize=8, label='Negative Spot Vol Diff'),
                       Line2D([0], [0], color='b', linewidth=2, label='Smoothed Diff (EWMA)'),
                       Line2D([0], [0], color='black', linewidth=2, alpha=0.5, label='BTC Price')]
    fig.legend(handles=legend_elements, loc='upper right')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig('volume_diff_btc3.png', dpi=300)
    plt.close()
    print("Visualization saved to volume_diff_btc3.png")

if __name__ == "__main__":
    asyncio.run(main())
