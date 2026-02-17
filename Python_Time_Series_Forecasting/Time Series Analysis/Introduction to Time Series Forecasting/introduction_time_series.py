# %% [markdown]
# # Setup

# %%
# Mount the drive (Google Colab specific)
from google.colab import drive
drive.mount('/content/drive')

# %%

# %%
# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import month_plot, quarter_plot, plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose

# %%


# %% [markdown]
# Time series data consists of observations collected at specific time intervals (daily, weekly, monthly, etc.). Unlike traditional cross-sectional data, time series have temporal ordering, and the sequence of observations matters. This ordering allows us to look for patterns such as trends, seasonal effects, or cycles over time.

# %%
# Load the Bitcoin dataset
df = pd.read_csv("bitcoin_price.csv")
df.head()

# %% [markdown]
# # Time Series Index

# %% [markdown]
# **Why Set a Datetime Index?**
# 
# By converting a column to a Datetime format and setting it as the DataFrame index, we gain access to powerful time-based functionality. This allows us to:
# 
# * Use resampling (e.g., converting daily data to weekly or monthly).
# * Slice data by date ranges (e.g., df.loc['2021'] to get data for 2021).
# * Extract date-related features (e.g., day of week, month, year).
# 

# %%
# Convert the "Date" column to a datetime object using the format YYYY-MM-DD.
# This step ensures that Pandas recognizes the values as dates, enabling time series functionality.
df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d")
df.head()

# %%
# Set "Date" as the index of the dataframe. This transforms the DataFrame into a time series,
# where the rows can be accessed and manipulated using date-based indexing.
df.set_index("Date", inplace=True)
df.head()

# %%
# Example of selecting data for a specific date:
df.loc['2021-11-09']

# %%
# Another way: read the CSV and directly set the index with parse_dates = True.
# This is often more concise when reading files directly.
df1 = pd.read_csv("bitcoin_price.csv", index_col="Date", parse_dates=True)
df1.head()

# %% [markdown]
# **Resampling**
# 
# Definition: Resampling aggregates the time series data from a higher frequency to a lower frequency (or vice versa).
# 
# Example: Switching from daily data to weekly or monthly data using df.resample("W").max() or df.resample("M").mean() can help reduce noise and reveal underlying trends more clearly.

# %%
# Resample the data on a weekly (W) basis and return the maximum values in each weekly window.
# Useful for reducing high-frequency data into weekly summaries.
df.resample("W").max()

# %% [markdown]
# # Exploratory Data Analysis

# %% [markdown]
# **Rolling (Moving) Averages**
# 
# **Purpose**: A rolling average (or moving average) smooths out short-term fluctuations and helps highlight longer-term trends or cycles.
# **Example**: A 7-day rolling average for daily data means each point is the average of the past 7 days, reducing volatility and noise.

# %%
# Generate a 7-day rolling average of the 'Close' price.
# Rolling averages (moving averages) help smooth out daily fluctuations.
df["7_day_closing_avg"] = df["Close"].rolling(window=7).mean()

# Plot both the daily 'Close' price and the 7-day rolling average for the year 2023.
# This visual comparison shows how smoothing reduces day-to-day noise.
df[["Close", "7_day_closing_avg"]].loc["2023"].plot()
plt.show()

# %%
# Find the month-end date ("ME") with the highest average closing price.
# 'idxmax()' returns the date corresponding to the maximum average.
df.resample("ME").mean()["Close"].idxmax()

# %%
# Preview the last 5 rows to check final entries and any newly created columns.
df.tail()

# %%
# Compute the daily percentage change in 'Close' price multiplied by 100.
# This shows the day-over-day return rate in percentage terms.
df["daily_returns_100%"] = df['Close'].pct_change() * 100

# %%
# Identify any days with more than a 10% change (absolute value).
# This flags significant volatility in the price data.
df[abs(df["daily_returns_100%"]) > 10]

# %% [markdown]
# # Data Visualization

# %%
# Simple plot of the Bitcoin daily closing price.
df["Close"].plot(title="Daily Closing Price")
plt.show()

# %%
# Create a variable for the 30-day rolling average of 'Volume'.
# This helps track long-term changes in trading volume.
df["30_day_rolling_vol"] = df["Volume"].rolling(window=30).mean()

# Plot the 30-day rolling volume on the default axis.
# Then plot the 'Close' price on a secondary y-axis to compare their movements visually.
df[["30_day_rolling_vol"]].plot(legend=True)
ax = df["Close"].plot(secondary_y=True, legend=True)
ax.set_ylabel("Closing Price")
plt.show()

# %% [markdown]
# **Correlation in Time Series**
# 
# **Pearson Correlation**: Measures linear correlation between two continuous variables. However, if time series have trends, Pearson correlation might be inflated or misleading.
# 
# **Spearman Correlation**: Measures the rank correlation, which can be more robust to outliers and non-normal distributions.
# 
# **Why caution?** In time series, data points are not independent (autocorrelation), and simple correlations can be deceptive if not interpreted carefully.

# %%
# Perform (Pearson) correlation between the 30-day rolling volume and the Closing price.
# Pearson correlation for time series can be misleading due to non-stationarity or trends,
# but it's a quick metric to see raw association.
print(df["30_day_rolling_vol"].corr(df["Close"]))

# Display the correlation matrix. Diagonals are always 1.
df[["Close", "30_day_rolling_vol"]].corr()

# %% [markdown]
# * Note: For time series, methods like Spearman correlation can sometimes be more robust
# * if the data are not normally distributed or contain outliers.

# %% [markdown]
# # Data Manipulation

# %%
# Check for missing values in each column. This is crucial for time series,
# as many models cannot handle missing data directly.
df.isnull().sum()

# %% [markdown]
# **Dealing with Missing Values**
# 
# `bfill()`: Uses the next valid observation to fill the gap, ideal when you assume that the next known value is a good proxy for the missing one.
# 
# **Interpolation**: Tries to estimate missing values based on known data points (linear interpolation, spline, etc.). This is often useful when the data changes in a predictable manner between observations.

# %%
# Fill missing values in the "30_day_rolling_vol" column with the next valid observation (bfill).
# If day 29 is missing, it takes day 30's value. This ensures no NaNs remain.
df["30_day_rolling_vol"] = df["30_day_rolling_vol"].bfill()

# %%
# Interpolate missing values in the "7_day_closing_avg" column linearly.
# This calculates intermediate values for any gaps.
df["7_day_closing_avg"] = df["7_day_closing_avg"].interpolate(method="linear")

# %%
# Check the day of week (Monday=0, Sunday=6) for each date index.
df.index.dayofweek

# %%
# Extract various time components as separate columns for potential feature engineering.
# This is often useful for capturing seasonality or day-of-week effects in models.
df["year"] = df.index.year
df["month"] = df.index.month
df["day"] = df.index.day
df["day_of_week"] = df.index.dayofweek
df["weekday"] = df.index.day_name()
df["weekday_numeric"] = df.index.weekday

# Create a boolean flag for weekend (Saturday=5, Sunday=6).
df["is_weekend"] = df["weekday_numeric"].isin([5, 6])
df.head()

# %% [markdown]
# **Feature Engineering: Lagged Values**
# 
# **Lagged Features**: Creating df["lag_1"] or df["lag_2"] helps capture the dependency of current values on previous values. For many time series models (AR, ARIMA), lagged terms are crucial for forecasting.
# 
# **Why it matters**: Financial time series (like Bitcoin) often show strong correlation between consecutive days.

# %%
# Create lag features for the 'Close' price.
# "lag_1" shifts the series by 1 day, "lag_2" by 2 days, etc.
# These can help predictive models capture short-term dependencies.
df["lag_1"] = df["Close"].shift(1)
df["lag_2"] = df["Close"].shift(2)
df.head()

# %% [markdown]
# # Seasonality

# %% [markdown]
# Seasonality is a pattern that repeats at regular intervals (e.g., daily, weekly, monthly, quarterly).
# 
# **Visualizing Monthly/Quarterly Patterns**: The `month_plot` and `quarter_plot` from `statsmodels` highlight how each month/quarter behaves across multiple years, making recurring patterns more evident.

# %%
# Monthly seasonality plot for the 'Close' price, resampled to monthly-end ("ME") mean.
# month_plot displays each month of the year separately, helping visualize seasonal patterns.
month_plot(df['Close'].resample('ME').mean(), ylabel="Closing")
plt.show()

# %%
# Quarterly seasonality plot using quarter_plot.
# The data is resampled at the quarter-end ("QE") and then the mean is plotted by quarter.
quarter_plot(df['Close'].resample('QE').mean(), ylabel="Closing")
plt.show()

# %%
# Load a second dataset of monthly chocolate revenue.
df_choco = pd.read_csv("choco_monthly_revenue.csv", index_col="Month with Year", parse_dates=True)
df_choco.head()

# %%
# Plot monthly seasonality for the 'revenue' column.
# This helps identify any seasonal patterns (e.g., holiday seasons) in chocolate sales.
month_plot(df_choco['revenue'], ylabel="revenue")
plt.show()

# %% [markdown]
# Seasonal_decompose only allows 1 seasonality

# %%
# 'seasonal_decompose' can only handle one seasonal period at a time.
# Decompose the 'Adj Close' series with a weekly (period=7) additive model.
decomposition = seasonal_decompose(df['Adj Close'],
                                   model='additive',
                                   period=7)
fig = decomposition.plot()
fig.set_size_inches(18, 10)
plt.show()

# %% [markdown]
# **Additive vs. Multiplicative Models**:
# * Additive: `time_series = trend + seasonality + residual` (suitable when seasonal variations are roughly constant in magnitude).
# * Multiplicative: `time_series = trend * seasonality * residual` (suitable when seasonal variations change proportionally with the level of the series).

# %%
# Seasonal decomposition for the chocolate revenue with a monthly (period=12) multiplicative model.
decomposition = seasonal_decompose(df_choco['revenue'],
                                   model='multiplicative',
                                   period=12)
fig = decomposition.plot()
fig.set_size_inches(18, 10)
plt.show()

# %% [markdown]
# # Auto-Correlation

# %% [markdown]
# Autocorrelation Function (ACF) measures how current values correlate with their own past values over different lags. It doesn’t control for intermediate lags.

# %%
# Autocorrelation (ACF) measures how current values of a series relate to its own past values.
fig, ax = plt.subplots(figsize=(12, 6))
plot_acf(df['Adj Close'], lags=100, ax=ax)
plt.show()

# %%
# Check info about df_choco
df_choco.info()

# %%
# Plot the ACF for the chocolate revenue. Lags=20 is enough for monthly data over 1+ year.
fig, ax = plt.subplots(figsize=(12, 6))
plot_acf(df_choco['revenue'], lags=20, ax=ax)
plt.show()

# %% [markdown]
# # Partial Auto-Correlation

# %% [markdown]
# Partial Autocorrelation Function (PACF) measures the correlation with a certain lag after removing the effects of shorter lags.
# 

# %%
# PACF explains the correlation of a time series with its own lags after removing the effects of
# intermediate lags. It's useful for identifying which lag(s) still have influence on the current value
# once others are accounted for.
fig, ax = plt.subplots(figsize=(12, 6))
plot_pacf(df['Adj Close'], lags=100, ax=ax)
plt.show()

# %% [markdown]
# * Note: Based on PACF for daily data, the most relevant lag is typically the previous day's price.

# %%
# PACF for chocolate revenue:
fig, ax = plt.subplots(figsize=(12, 6))
plot_pacf(df_choco['revenue'], lags=20, ax=ax)
plt.show()

# %%
!pip freeze


