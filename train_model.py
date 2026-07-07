import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# Load data
df = pd.read_csv("data/archive/tmdb_5000_movies.csv")

# Select features
df = df[['budget', 'popularity', 'runtime', 'vote_average', 'vote_count', 'revenue']]
df = df[df['revenue'] > 0]
df = df[df['budget'] > 0]
df = df.dropna()

X = df[['budget', 'popularity', 'runtime', 'vote_average', 'vote_count']]
y = df['revenue']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))

joblib.dump(model, "model/boxoffice_model.pkl")