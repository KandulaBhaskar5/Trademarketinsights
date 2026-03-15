import time
import yfinance as yf
import pandas as pd

def data_fetcher(symbol):
    symbol = symbol.strip().upper()

    # Try smaller periods first to reduce Yahoo blocking
    periods = ["1y", "2y", "5y"]

    for period in periods:
        try:
            df = yf.download(
                symbol,
                period=period,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False
            )

            if df is not None and not df.empty:
                df.reset_index(inplace=True)

                required_cols = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
                for col in required_cols:
                    if col not in df.columns:
                        return None

                df = df[required_cols]
                df.columns = ['date', 'open', 'high', 'low', 'close', 'volume']
                return df

        except Exception as e:
            print(f"Yahoo fetch failed for {symbol} ({period}):", e)

        time.sleep(1)  # prevent rate limiting

    # ❗ All attempts failed
    return None
