import pandas as pd
import matplotlib.pyplot as plt

# Read dataset
data = pd.read_csv("train.csv")

# Convert Order Date to datetime
data["Order Date"] = pd.to_datetime(data["Order Date"], format="mixed", dayfirst=True)

# Group sales by date
sales_data = data.groupby("Order Date")["Sales"].sum().reset_index()

# Print first 5 rows
print(sales_data.head())

# Plot sales graph
plt.figure(figsize=(10,5))
plt.plot(sales_data["Order Date"], sales_data["Sales"])
plt.title("Sales Over Time")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.show()

from sklearn.linear_model import LinearRegression
import numpy as np

# Convert dates into numbers
sales_data["Days"] = (sales_data["Order Date"] - sales_data["Order Date"].min()).dt.days

# Features (X) and Target (y)
X = sales_data[["Days"]]
y = sales_data["Sales"]

# Create and train the model
model = LinearRegression()
model.fit(X, y)

print("Model trained successfully!")
# Predict sales for the next 30 days
future_days = np.arange(X["Days"].max() + 1, X["Days"].max() + 31).reshape(-1, 1)

predictions = model.predict(future_days)

print("\nPredicted Sales for Next 30 Days:")
print(predictions)
plt.figure(figsize=(10,5))

# Actual sales
plt.plot(sales_data["Days"], y, label="Actual Sales")

# Predicted future sales
plt.plot(future_days, predictions, label="Predicted Sales")

plt.xlabel("Days")
plt.ylabel("Sales")
plt.title("Sales Forecast")
plt.legend()

plt.show()
# Plot predicted sales
plt.figure(figsize=(10,5))
plt.plot(future_days, predictions, color="red")
plt.title("Predicted Sales for Next 30 Days")
plt.xlabel("Future Days")
plt.ylabel("Predicted Sales")
plt.grid(True)
plt.show()


from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Predict on the training data
y_pred = model.predict(X)

# Calculate evaluation metrics
mae = mean_absolute_error(y, y_pred)
mse = mean_squared_error(y, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y, y_pred)

print("\n----- Model Evaluation -----")
print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
print("Root Mean Squared Error (RMSE):", rmse)
print("R² Score:", r2)