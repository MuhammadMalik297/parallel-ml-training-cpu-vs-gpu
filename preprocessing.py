import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Load dataset
df = pd.read_csv("pdc_dataset_with_target.csv", encoding='latin1')  # fallback to latin1 to read non-UTF8 content

# Drop columns with too many missing values (optional)
threshold = 0.5  # drop columns with more than 50% missing values
df = df.loc[:, df.isnull().mean() < threshold]

# Separate features and target
X = df.drop(columns=['target']) if 'target' in df.columns else df.iloc[:, :-1]
y = df['target'] if 'target' in df.columns else df.iloc[:, -1]

# Encode categorical features
for col in X.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))

# Handle missing values
imputer = SimpleImputer(strategy='mean')
X_imputed = imputer.fit_transform(X)

# Scale numeric features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

# Convert back to DataFrame
X_processed = pd.DataFrame(X_scaled, columns=X.columns)

# Reattach target
processed_df = pd.concat([X_processed, y.reset_index(drop=True)], axis=1)

# Save to UTF-8 encoded CSV
processed_df.to_csv("preprocessed_data.csv", index=False, encoding='utf-8')

print("Preprocessing complete. File saved as 'preprocessed_data.csv'.")
