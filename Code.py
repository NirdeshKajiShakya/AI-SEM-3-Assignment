import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# 1. LOAD DATA
df = pd.read_csv("E:\\Notes\\INtro to Ai\\Code\\winemag-data-130k-v2.csv")

# 2. PREPROCESSING
# Removing rows without price (as discussed in Methodology)
df = df.dropna(subset=['price'])

# Creating the Target: 1 = Premium (90+ points), 0 = Standard
df['quality_label'] = (df['points'] >= 90).astype(int)

# Encoding 'country' so the computer can understand it
le = LabelEncoder()
df['country_encoded'] = le.fit_transform(df['country'].astype(str))

# 3. SELECTING FEATURES
X = df[['price', 'country_encoded']]
y = df['quality_label']

# 4. DATA SPLITTING (80% Training, 20% Testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. FEATURE SCALING (Crucial for k-NN distance calculations)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. TRAINING THE k-NN MODEL
knn = KNeighborsClassifier(n_neighbors=5) # Initial k=5
knn.fit(X_train_scaled, y_train)

# 7. MAKING PREDICTIONS
y_pred = knn.predict(X_test_scaled)

# 8. GENERATING RESULTS FOR CHAPTER 4
print(f"Accuracy: {accuracy_score(y_test, y_pred)}")
print(classification_report(y_test, y_pred))

# Plotting Confusion Matrix for the report
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix: Wine Quality')
plt.show()