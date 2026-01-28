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

# Save mean and std for normalization
age_mean, salary_mean = X_raw[:, 0].mean(), X_raw[:, 1].mean()
age_std, salary_std = X_raw[:, 0].std(), X_raw[:, 1].std()

# Normalize features
X_norm = np.copy(X_raw)
X_norm[:, 0] = (X_raw[:, 0] - age_mean) / age_std
X_norm[:, 1] = (X_raw[:, 1] - salary_mean) / salary_std

# Create polynomial features: 1 (bias), x1, x2, x1^2, x2^2, x1*x2
x1 = X_norm[:, 0]
x2 = X_norm[:, 1]
X_poly = np.column_stack((
    np.ones(X_norm.shape[0]),  # bias
    x1,
    x2,
    x1 ** 2,
    x2 ** 2,
    x1 * x2
))

# -----------------------------
# 2. Define Logistic Regression Functions
# -----------------------------
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def compute_cost(X, y, theta):
    m = len(y)
    h = sigmoid(X @ theta)
    epsilon = 1e-5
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
theta_init = np.zeros((X_poly.shape[1], 1))
alpha = 0.1
iterations = 4000

theta_trained, cost_history = gradient_descent(X_poly, y, theta_init, alpha, iterations)
y_pred = predict(X_poly, theta_trained)
accuracy = compute_accuracy(y_pred, y)
print(f"Training Accuracy with Polynomial Features: {accuracy:.2f}%")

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

    # Create polynomial features
    x_input = np.array([[
        1,
        age_norm,
        salary_norm,
        age_norm ** 2,
        salary_norm ** 2,
        age_norm * salary_norm
    ]])

    # Predict probability
    prob = sigmoid(x_input @ theta_trained)[0, 0]
    prediction = 1 if prob >= 0.5 else 0

    print(f"\nUser Input: Age = {age}, Salary = {salary}")
    print(f"Predicted Probability of Purchase: {prob:.2f}")
    if prediction == 1:
        print("✅ Prediction: User WILL BUY the product.")
    else:
        print("❌ Prediction: User will NOT buy the product.")

# Input from user
age = int(input("Enter age of customer: "))
salary = float(input("Enter salary of customer: "))
predict_user_purchase(age, salary)
