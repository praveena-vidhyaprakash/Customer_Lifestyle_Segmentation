import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
import joblib

# Load dataset
df = pd.read_csv('customer_data.csv')

# Select features
features = ['visits_per_month', 'avg_monthly_spend', 'categories_visited', 'discount_usage', 'loyalty_score']
X = df[features]

# Build pipeline
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('pca', PCA(n_components=2)),
    ('kmeans', KMeans(n_clusters=3, random_state=42))
])

# Fit and save model
pipeline.fit(X)
joblib.dump(pipeline, 'pipeline.pkl')
print("Model trained and saved as pipeline.pkl")

