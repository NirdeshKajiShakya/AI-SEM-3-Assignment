import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_curve, auc

# 1. LOAD THE DATA (Make sure your CSV file is in the same folder!)
df = pd.read_csv('winemag-data-130k-v2.csv')

# 2. QUICK PREPROCESSING
df = df.dropna(subset=['price'])
df['quality_label'] = (df['points'] >= 90).astype(int)
le = LabelEncoder()
df['country_encoded'] = le.fit_transform(df['country'].astype(str))

# 3. SET FEATURES AND TARGET
X = df[['price', 'country_encoded']]
y = df['quality_label']

# 4. SPLIT AND SCALE
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. DEFINE AND TRAIN THE MODEL (This defines 'knn')
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)

# 6. NOW GENERATE THE ROC CURVE
y_probs = knn.predict_proba(X_test_scaled)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_probs)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('False Positive Rate (FPR)')
plt.ylabel('True Positive Rate (TPR)')
plt.title('Receiver Operating Characteristic (ROC)')
plt.legend(loc="lower right")
plt.show()