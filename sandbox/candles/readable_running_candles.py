#!/usr/bin/env python3
"""
Create readable console output for running candles data
"""

import pandas as pd
import numpy as np

def display_readable_format():
    """Display the running candles data in a more readable format"""
    
    # Read the exported CSV files
    original_df = pd.read_csv('/mnt/c/Users/krajcovic/Documents/GitHub/ATS_4/sandbox/original_trades.csv', 
                             index_col=0, parse_dates=True)
    running_df = pd.read_csv('/mnt/c/Users/krajcovic/Documents/GitHub/ATS_4/sandbox/running_candles.csv', 
                            index_col=0, parse_dates=True)
    
    print("🔍 RUNNING CANDLES - READABLE FORMAT")
    print("=" * 120)
    print()
    
    # Group by bucket for cleaner display
    for bucket_id in sorted(running_df['bucket_id'].unique()):
        bucket_data = running_df[running_df['bucket_id'] == bucket_id]
        
        start_time = bucket_data.index[0].strftime('%H:%M:%S.%f')[:-3]  # Show milliseconds
        end_time = bucket_data.index[-1].strftime('%H:%M:%S.%f')[:-3]
        
        print(f"📦 BUCKET {bucket_id} - Time Range: {start_time} to {end_time}")
        print("-" * 120)
        print("Trade |    Time     | Trade  | Trade |   RUNNING CANDLE OHLCV (cumulative from bucket start)   | Cum.  ")
        print("  #   |             | Price  | Vol   |   Open   |   High   |   Low    |  Close   | Volume | Volume")
        print("-" * 120)
        
        trade_num = 1
        for idx, row in bucket_data.iterrows():
            time_str = idx.strftime('%H:%M:%S.%f')[:-3]  # milliseconds
            trade_price = row['trade_price']
            trade_vol = int(row['trade_volume'])
            
            open_price = row['open']
            high_price = row['high'] 
            low_price = row['low']
            close_price = row['close']
            cum_vol = int(row['cumulative_volume'])
            
            print(f"{trade_num:5d} | {time_str} | {trade_price:6.5f} | {trade_vol:5d} | " +
                  f"{open_price:8.5f} | {high_price:8.5f} | {low_price:8.5f} | {close_price:8.5f} | " +
                  f"{trade_vol:5d} | {cum_vol:6d}")
            
            # Add explanatory notes for key trades
            if trade_num == 1:
                print(f"      |             |        |       |          ↳ First trade sets O=H=L=C={trade_price:.5f}")
            elif bucket_id == 0 and trade_num == 2:
                print(f"      |             |        |       |          ↳ Low drops to {low_price:.5f} (new minimum)")
            elif bucket_id == 0 and trade_num == 5:
                print(f"      |             |        |       |          ↳ HIGH EXPANDS to {high_price:.5f}! (new maximum)")
            elif bucket_id == 1 and trade_num == 1:
                print(f"      |             |        |       |          ↳ NEW BUCKET - All values reset to {trade_price:.5f}")
            elif bucket_id == 2 and trade_num == 2:
                print(f"      |             |        |       |          ↳ High jumps to {high_price:.5f} (bucket maximum)")
            elif bucket_id == 2 and trade_num == 6:
                print(f"      |             |        |       |          ↳ Low drops to {low_price:.5f} (new bucket minimum)")
            
            trade_num += 1
        
        # Bucket summary
        final_row = bucket_data.iloc[-1]
        print("-" * 120)
        print(f"BUCKET {bucket_id} FINAL STATE:")
        print(f"   • Duration: {(bucket_data.index[-1] - bucket_data.index[0]).total_seconds():.1f} seconds")
        print(f"   • Trades: {len(bucket_data)} transactions")
        print(f"   • OHLCV: O={final_row['open']:.5f} H={final_row['high']:.5f} L={final_row['low']:.5f} C={final_row['close']:.5f} V={int(final_row['cumulative_volume'])}")
        print(f"   • Price Range: {final_row['high'] - final_row['low']:.5f} ({((final_row['high'] - final_row['low'])/final_row['open']*100):.2f}% of open)")
        print()
    
    print("📊 OVERALL SUMMARY")
    print("=" * 80)
    print(f"Total Trades Processed: {len(running_df)}")
    print(f"Time Range: {running_df.index[0].strftime('%H:%M:%S.%f')[:-3]} to {running_df.index[-1].strftime('%H:%M:%S.%f')[:-3]}")
    print(f"Total Duration: {(running_df.index[-1] - running_df.index[0]).total_seconds():.1f} seconds")
    print(f"Buckets Created: {len(running_df['bucket_id'].unique())}")
    print(f"Total Volume: {int(running_df['trade_volume'].sum()):,}")
    print()
    
    # Show price evolution across buckets
    print("📈 PRICE EVOLUTION ACROSS BUCKETS")
    print("-" * 60)
    print("Bucket |   Open   |   High   |   Low    |  Close   | Range")
    print("-" * 60)
    
    for bucket_id in sorted(running_df['bucket_id'].unique()):
        bucket_final = running_df[running_df['bucket_id'] == bucket_id].iloc[-1]
        price_range = bucket_final['high'] - bucket_final['low']
        
        print(f"  {bucket_id:2d}   | {bucket_final['open']:8.5f} | {bucket_final['high']:8.5f} | " +
              f"{bucket_final['low']:8.5f} | {bucket_final['close']:8.5f} | {price_range:6.5f}")
    
    print("-" * 60)
    print()
    
    # Key insights
    print("💡 KEY INSIGHTS:")
    print("   • Each trade shows cumulative OHLCV from its bucket start")
    print("   • Open stays constant within each bucket (first trade price)")
    print("   • High/Low expand as new extremes are reached")
    print("   • Close always equals the individual trade price")
    print("   • Volume accumulates within each bucket")
    print("   • New buckets completely reset all OHLCV values")
    print()
    print("✅ This is perfect for real-time candle building and progressive analytics!")

if __name__ == "__main__":
    display_readable_format()