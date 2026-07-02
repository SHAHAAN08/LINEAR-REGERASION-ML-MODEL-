from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# ==========================
# Dataset
# X = [Engine Size (L), Speed (km/h)]
# y = Fuel Efficiency (km/L)
# ==========================

X = [
    [0.66, 40],
    [0.66, 60],
    [0.66, 80],

    [1.0, 40],
    [1.0, 60],
    [1.0, 80],

    [1.2, 40],
    [1.2, 60],
    [1.2, 80],

    [1.5, 40],
    [1.5, 60],
    [1.5, 80],
    [1.5, 100],

    [1.8, 60],
    [1.8, 80],
    [1.8, 100],

    [2.0, 80],
    [2.0, 100],

    [2.5, 100],
    [2.5, 120],

    [2.8, 100],
    [2.8, 120]
]

y = [
    24, 22, 20,
    21, 19, 17,
    20, 18, 16,
    18, 16, 15, 14,
    15, 14, 12,
    13, 11,
    10, 9,
    9, 8
]

# ==========================
# Split Dataset
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================
# Train Model
# ==========================

model = LinearRegression()
model.fit(X_train, y_train)

# ==========================
# Test Model
# ==========================

y_pred = model.predict(X_test)

print("========== MODEL REPORT ==========")
print(f"Mean Squared Error : {mean_squared_error(y_test, y_pred):.2f}")
print(f"R2 Score           : {r2_score(y_test, y_pred):.2f}")
print(f"Coefficients       : {model.coef_}")
print(f"Intercept          : {model.intercept_:.2f}")
print("==================================")

# ==========================
# User Prediction
# ==========================

while True:
    print("\n----- Fuel Efficiency Prediction -----")

    engine = float(input("Enter Engine Size (L): "))
    speed = float(input("Enter Speed (km/h): "))

    prediction = model.predict([[engine, speed]])

    print(f"\nPredicted Fuel Efficiency: {prediction[0]:.2f} km/L")

    choice = input("\nPredict again? (y/n): ").lower()

    if choice != "y":
        print("\nThank you for using the predictor!")
        break