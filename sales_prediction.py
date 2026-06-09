import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# Get the directory of the current script
base_dir = os.path.dirname(os.path.abspath(__file__))

# 1. Load the dataset
print("Loading advertising spend dataset...")
csv_path = os.path.join(base_dir, "Advertising.csv")
df = pd.read_csv(csv_path)

# Drop the index column if present
if 'Unnamed: 0' in df.columns:
    df = df.drop(columns=['Unnamed: 0'])

print("Dataset preview:")
print(df.head())

# Plot correlation matrix
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Heatmap")
plt.savefig(os.path.join(base_dir, "correlation_heatmap.png"))
plt.close()

# 2. Split dataset into Features (X) and Target (y)
X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Train a Linear Regression model
print("Training Linear Regression model...")
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Evaluate the model
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print(f"R-squared Score on Test Set: {r2 * 100:.2f}%")
print(f"Mean Absolute Error (MAE): {mae:.2f} units")

# Print the model coefficients (ROI of each spend channel)
print("\nAdvertising Channel Coefficients (ROI):")
for feature, coef in zip(X.columns, model.coef_):
    print(f"  {feature}: {coef:.4f}")

# Plot Actual vs Predicted sales
plt.figure(figsize=(8, 6))
sns.scatterplot(x=y_test, y=y_pred, alpha=0.7, color='purple')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], '--r', linewidth=2)
plt.title("Actual vs. Predicted Sales")
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.savefig(os.path.join(base_dir, "actual_vs_predicted_sales.png"))
plt.close()
print("Plots saved successfully!")
