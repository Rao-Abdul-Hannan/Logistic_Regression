import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# 1. Load and Preprocess Data
# -----------------------------
df = pd.read_csv("Social_Network_Ads.csv")

# Extract features and target
X_raw = df[['Age', 'EstimatedSalary']].values
y = df['Purchased'].values.reshape(-1, 1)

# Save mean and std for realistic predictions later
age_mean, salary_mean = X_raw[:, 0].mean(), X_raw[:, 1].mean()
age_std, salary_std = X_raw[:, 0].std(), X_raw[:, 1].std()

# Normalize features
X_norm = np.copy(X_raw)
X_norm[:, 0] = (X_raw[:, 0] - age_mean) / age_std
X_norm[:, 1] = (X_raw[:, 1] - salary_mean) / salary_std

# Add intercept (bias) term
X = np.hstack((np.ones((X_norm.shape[0], 1)), X_norm))

# -----------------------------
# 2. Define Logistic Regression Functions
# -----------------------------
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def compute_cost(X, y, theta):
    m = len(y)
    h = sigmoid(X @ theta)
    epsilon = 1e-5  # to avoid log(0)
    cost = -1/m * (y.T @ np.log(h + epsilon) + (1 - y).T @ np.log(1 - h + epsilon))
    return cost[0, 0]

def gradient_descent(X, y, theta, alpha, num_iters):
    m = len(y)
    cost_history = []
    for _ in range(num_iters):
        h = sigmoid(X @ theta)
        gradient = (1/m) * (X.T @ (h - y))
        theta -= alpha * gradient
        cost = compute_cost(X, y, theta)
        cost_history.append(cost)
    return theta, cost_history

def predict(X, theta):
    return (sigmoid(X @ theta) >= 0.5).astype(int)

def compute_accuracy(y_pred, y_true):
    return np.mean(y_pred == y_true) * 100

# -----------------------------
# 3. Train the Model
# -----------------------------
theta_init = np.zeros((X.shape[1], 1))
alpha = 0.01
iterations = 5000

theta_trained, cost_history = gradient_descent(X, y, theta_init, alpha, iterations)
y_pred = predict(X, theta_trained)
accuracy = compute_accuracy(y_pred, y)
print(f"Training Accuracy: {accuracy:.2f}%")

# -----------------------------
# 4. Plot Log Loss Over Iterations
# -----------------------------
def plot_log_loss(cost_history):
    plt.figure(figsize=(8, 6))
    plt.plot(range(len(cost_history)), cost_history, color='blue')
    plt.xlabel("Iterations")
    plt.ylabel("Log Loss (Cost)")
    plt.title("Log Loss vs Iterations")
    plt.grid(True)
    plt.show()

plot_log_loss(cost_history)

# -----------------------------
# 5. Predict for New User Input
# -----------------------------
def predict_user_purchase(age, salary):
    # Normalize inputs
    age_norm = (age - age_mean) / age_std
    salary_norm = (salary - salary_mean) / salary_std
    x_input = np.array([[1, age_norm, salary_norm]])
    
    # Predict probability
    prob = sigmoid(x_input @ theta_trained)[0, 0]
    prediction = 1 if prob >= 0.5 else 0
    
    print(f"\nUser Input: Age = {age}, Salary = {salary}")
    print(f"Predicted Probability of Purchase: {prob:.2f}")
    if prediction == 1:
        print("✅ Prediction: User WILL BUY the product.")
    else:
        print("❌ Prediction: User will NOT buy the product.")

age = int(input("Enter age of customer: "))
salary = float(input("Enter salary of customer: "))

# Example usage
predict_user_purchase(age, salary)