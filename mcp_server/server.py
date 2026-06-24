# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from fastmcp import FastMCP
import yfinance as yf
import pmdarima as pm
import math

# Create a FastMCP server
mcp = FastMCP("Quantitative Tools MCP Server")

@mcp.tool()
def get_historical_market_data(ticker: str, period: str = "1mo") -> dict:
    """Fetch historical market data (closing prices) for a given ticker and period.

    Args:
        ticker: The stock/asset ticker symbol (e.g., 'AAPL', 'MSFT').
        period: The historical period to fetch (e.g., '1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y', '10y', 'ytd', 'max').
    """
    ticker_data = yf.Ticker(ticker)
    hist = ticker_data.history(period=period)
    if hist.empty:
        raise ValueError(f"No historical data found for ticker '{ticker}' with period '{period}'.")
    
    # Close prices Series - drop any NaN values to prevent JSON serialization errors
    close_prices = hist['Close'].dropna()
    if close_prices.empty:
        raise ValueError(f"All retrieved close prices for ticker '{ticker}' with period '{period}' are NaN.")
    
    # Convert index (dates) to string format and prices to float
    return {date.strftime('%Y-%m-%d'): float(price) for date, price in close_prices.items()}

@mcp.tool()
def calculate_arima_forecast(prices: list[float], steps: int) -> list[float]:
    """Calculate an ARIMA forecast on a list of numerical closing prices.

    Args:
        prices: A list of numerical closing prices.
        steps: The number of steps (days) to forecast into the future.
    """
    if not prices:
        raise ValueError("The prices list cannot be empty.")
    if steps <= 0:
        raise ValueError("The steps parameter must be a positive integer.")
    
    # Filter out any non-finite values (NaN, Inf, None) from the input prices list
    clean_prices = [
        float(p) for p in prices 
        if p is not None and not math.isnan(p) and not math.isinf(p)
    ]
    
    if len(clean_prices) < 5:
        raise ValueError("At least 5 valid finite price points are required to fit the ARIMA model.")

    try:
        # Fit an auto_arima model
        model = pm.auto_arima(clean_prices, error_action='ignore', suppress_warnings=True)
        forecast = model.predict(n_periods=steps)
        # Ensure we return native Python float values and filter out any non-finite values
        return [
            float(x) for x in forecast 
            if not math.isnan(x) and not math.isinf(x)
        ]
    except Exception as e:
        raise RuntimeError(f"ARIMA forecasting failed: {str(e)}")

if __name__ == "__main__":
    import os
    # If PORT env var is present (like in Cloud Run), run as SSE server, binding to 0.0.0.0 and PORT
    port = os.environ.get("PORT")
    if port:
        mcp.run("sse", host="0.0.0.0", port=int(port))
    else:
        mcp.run()
