import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

data = pd.DataFrame({
    "area": [1000, 1500, 2000, 2500, 3000],
    "bedrooms": [2, 3, 3, 4, 4],
    "bathrooms": [1, 2, 2, 3, 3],
    "parking": [1, 1, 2, 2, 3],
    "floors": [1, 1, 2, 2, 3],
    "price": [50000, 75000, 100000, 130000, 160000]
})

X = data.drop("price", axis=1)
y = data["price"]

model = LinearRegression()
model.fit(X, y)

# IMPORTANT FIX: use wb (write binary)
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained and saved correctly!")