import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import pickle

# Load the dataset
df = pd.read_csv('anemia data from Kaggle.csv')

# Display basic info
print("Dataset shape:", df.shape)
print("\nColumn names:", df.columns.tolist())
print("\nFirst few rows:")
print(df.head())

# Prepare features and target
# Based on the app, it uses Gender, Hemoglobin, and MCV
X = df[['Gender', 'Hemoglobin', 'MCV']]
y = df['Result']  # Assuming the target column is 'Result'

print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)
print("\nClass distribution:")
print(y.value_counts())

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest model
print("\nTraining Random Forest model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)
print(f"\nTraining accuracy: {train_score:.4f}")
print(f"Testing accuracy: {test_score:.4f}")

# Save the model
with open('random_forest_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("\nModel saved successfully as 'random_forest_model.pkl'")
