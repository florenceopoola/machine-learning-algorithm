# Step 1: Imports
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns

# Step 2: Load the dataset
df = pd.read_csv('Microsoft_malware_dataset_min.csv')  # Rename as per your filename

# Step 3: Basic exploration
print(df.info())
print(df.describe())
print(df.isnull().sum())

# Step 4: Handle missing values (drop or fill)
df = df.dropna(axis=1, thresh=0.8*len(df))  # Drop columns with >20% missing
df = df.fillna(df.median(numeric_only=True))

# Step 5: Remove duplicates
df.drop_duplicates(inplace=True)

# Step 6: Encode categorical features
label_encoders = {}
for col in df.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# Step 7: Feature selection
X = df.drop('HasDetections', axis=1)
y = df['HasDetections']

# Step 8: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 9: Train Decision Tree
clf = DecisionTreeClassifier(random_state=42, max_depth=5)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

# Step 10: Evaluation
print(classification_report(y_test, y_pred))

# ROC Curve
y_prob = clf.predict_proba(X_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = roc_auc_score(y_test, y_prob)

plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Decision Tree")
plt.legend()
plt.grid()
plt.show()


from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# Step 1: Drop target
df_unsup = df.drop('HasDetections', axis=1)

# Step 2: Normalize data
scaler = StandardScaler()
df_scaled = scaler.fit_transform(df_unsup)

# Step 3: Elbow method to find optimal k
inertia = []
K_range = range(2, 11)
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(df_scaled)
    inertia.append(kmeans.inertia_)

plt.plot(K_range, inertia, marker='o')
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method for Optimal K")
plt.grid()
plt.show()

# Step 4: Fit KMeans with optimal k (assume 3 for this example)
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(df_scaled)

# Step 5: Visualize clusters using PCA
pca = PCA(n_components=2)
reduced_data = pca.fit_transform(df_scaled)

plt.figure(figsize=(8,6))
plt.scatter(reduced_data[:,0], reduced_data[:,1], c=clusters, cmap='viridis', s=50)
plt.title("K-Means Clustering (PCA Reduced)")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.colorbar(label='Cluster')
plt.grid()
plt.show()

# Optional: Evaluate cluster quality
score = silhouette_score(df_scaled, clusters)
print(f"Silhouette Score: {score:.3f}")




Silhouette Score: 0.203

