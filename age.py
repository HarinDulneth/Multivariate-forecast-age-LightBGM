import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error

# Load and preprocess data
df = pd.read_csv('academic_enrollment_dataset.csv')
df['Date'] = df['Year'].astype(str) + '-' + df['Semester']
df = df.sort_values(['Year', 'Semester'], key=lambda x: x.map({'Spring': 0, 'Summer': 1, 'Fall': 2}))

# Feature Engineering
# 1. Lag features for Mean_Age
df['Mean_Age_Lag1'] = df['Mean_Age'].shift(1)
df['Mean_Age_Lag2'] = df['Mean_Age'].shift(2)

# 2. Semester as a categorical feature
df['Semester_Code'] = df['Semester'].map({'Spring': 0, 'Summer': 1, 'Fall': 2})

# 3. Time index
df['Time'] = np.arange(len(df))

# 4. Drop missing values from lag features
df.dropna(inplace=True)

# Define features and target
features = ['Time', 'Semester_Code', 'Mean_Age_Lag1', 'Mean_Age_Lag2', 'Enrolled_Students']
X = df[features]
y = df['Mean_Age']  # Directly predict Mean_Age (not differences)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# Train model
model = lgb.LGBMRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)
model.fit(X_train, y_train)

# Predictions
train_pred = model.predict(X_train)
test_pred = model.predict(X_test)

# Evaluate
print(f"Train MAE: {mean_absolute_error(y_train, train_pred):.3f}")
print(f"Test MAE: {mean_absolute_error(y_test, test_pred):.3f}")

# Forecast future values (2025 Summer to 2030 Fall)
future_steps = 17
forecast = []
last_row = df.iloc[-1][features].values.reshape(1, -1)

for _ in range(future_steps):
    # Predict next step
    pred = model.predict(last_row)[0]
    forecast.append(pred)
    
    # Update features for next prediction
    new_time = last_row[0, 0] + 1
    new_semester = (last_row[0, 1] + 1) % 3  # Cycle through semesters
    new_lag1 = pred
    new_lag2 = last_row[0, 2]  # Previous lag1 becomes lag2
    
    # Assume Enrolled_Students remains constant (or replace with forecasted values)
    last_row = np.array([[new_time, new_semester, new_lag1, new_lag2, last_row[0, 4]]])

# Generate forecast dates
forecast_dates = []
year = 2025
semesters = ['Summer', 'Fall']
for _ in range(future_steps):
    for sem in semesters.copy():
        forecast_dates.append(f"{year}-{sem}")
        if sem == 'Fall':
            year += 1
            semesters = ['Spring', 'Summer', 'Fall']
    if len(forecast_dates) >= future_steps:
        break
forecast_dates = forecast_dates[:future_steps]

plt.figure(figsize=(15, 6))

# Historical data
plt.plot(df['Date'], df['Mean_Age'], 'b-', label='Historical Data')

# Forecast
plt.plot(forecast_dates, forecast, 'ro--', markersize=5, label='Forecasted Deviations')

plt.title('Mean Age: Actual vs Forecasted Deviations')
plt.xlabel('Year-Semester')
plt.ylabel('Mean Age')
plt.xticks(rotation=45)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()