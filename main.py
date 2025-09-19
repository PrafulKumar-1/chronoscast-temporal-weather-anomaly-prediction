import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# Generate synthetic historical weather data
def generate_synthetic_data(start_date, num_days):
    dates = [start_date + timedelta(days=i) for i in range(num_days)]
    avg_temp = 15 + 10 * np.sin(2 * np.pi * np.arange(num_days) / 365)  # Seasonal average
    temp_anomalies = np.random.normal(0, 2, num_days)  # Random anomalies
    actual_temp = avg_temp + temp_anomalies
    data = {'date': dates, 'avg_temp': avg_temp, 'actual_temp': actual_temp, 'anomaly': temp_anomalies}
    return pd.DataFrame(data)

# Set parameters for data generation
start_date = datetime(2010, 1, 1)
num_days = 365 * 5  # 5 years of data

# Generate the data
df = generate_synthetic_data(start_date, num_days)

# Feature Engineering: Create lagged anomaly features
def create_lagged_features(df, lag=7):
    df['anomaly_lag1'] = df['anomaly'].shift(1)
    df['anomaly_lag7'] = df['anomaly'].shift(lag)
    df = df.dropna() # Drop rows with NaN due to shifting
    return df

df = create_lagged_features(df)

# Prepare data for modeling
X = df[['avg_temp', 'anomaly_lag1', 'anomaly_lag7']]
y = df['anomaly']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a Random Forest Regressor model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error: {mse}")

# Visualize the results
plt.figure(figsize=(12, 6))
plt.plot(df['date'][-len(y_test):], y_test, label='Actual Anomaly')
plt.plot(df['date'][-len(y_test):], y_pred, label='Predicted Anomaly')
plt.xlabel('Date')
plt.ylabel('Temperature Anomaly')
plt.title('Weather Anomaly Prediction')
plt.legend()
plt.grid(True)
plt.show()