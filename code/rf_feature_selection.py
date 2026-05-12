# rf_feature_selection.py

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns

# 1. Load Dataset
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# 2. Preprocessing: Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Feature Selection: Select top 10 features using RFE
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rfe = RFE(estimator=rf, n_features_to_select=10)
X_rfe = rfe.fit_transform(X_scaled, y)

# 4. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X_rfe, y, test_size=0.2, random_state=42)

# 5. Train Random Forest
rf.fit(X_train, y_train)

# 6. Predictions and Evaluation
y_pred = rf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {acc:.4f}")
print(classification_report(y_test, y_pred))

# 7. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.savefig("../results/rf_confusion_matrix.png")
plt.show()

# 8. Feature Importance Plot
feature_importances = pd.Series(rf.feature_importances_, index=X.columns[rfe.support_])
feature_importances.sort_values(ascending=True).plot(kind='barh', figsize=(8,6), color='teal')
plt.title("Feature Importance (Top 10 Features)")
plt.savefig("../results/rf_feature_importance.png")
plt.show()