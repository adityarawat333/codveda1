import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

df = pd.read_csv("data.csv")

print("Original Dataset:\n", df)

X = df.drop("Name", axis=1)

numeric_cols = ["Age", "Salary"]
categorical_cols = ["Department"]

num_imputer = SimpleImputer(strategy="mean")
cat_imputer = SimpleImputer(strategy="most_frequent")

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(), categorical_cols)
    ]
)

X[numeric_cols] = num_imputer.fit_transform(X[numeric_cols])
X[categorical_cols] = cat_imputer.fit_transform(X[categorical_cols])

print("\nAfter Handling Missing Values:\n", X)

X_processed = preprocessor.fit_transform(X)

print("\nFinal Processed Data:\n", X_processed)

X_train, X_test = train_test_split(X_processed, test_size=0.2, random_state=42)

print("\nTrain Shape:", X_train.shape)
print("Test Shape:", X_test.shape)
