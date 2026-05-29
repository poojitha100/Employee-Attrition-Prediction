import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")

# Convert target column
data['Attrition'] = data['Attrition'].map({'Yes': 1, 'No': 0})

# Drop unnecessary columns
data = data.drop(['EmployeeCount', 'Over18', 'StandardHours', 'EmployeeNumber'], axis=1)

# Convert categorical to numeric
data = pd.get_dummies(data, drop_first=True)

# Split data
X = data.drop('Attrition', axis=1)
y = data['Attrition']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42,
    stratify=y
)

# Train model (improved parameters)
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

tn, fp, fn, tp = cm.ravel()

print("\n--- CONFUSION MATRIX IN WORDS ---\n")

print(f"Employees who ACTUALLY stayed and model predicted STAY: {tn}")
print(f"Employees who ACTUALLY stayed but model predicted LEAVE: {fp}")
print(f"Employees who ACTUALLY left but model predicted STAY: {fn}")
print(f"Employees who ACTUALLY left and model predicted LEAVE: {tp}")

print("\n--- SIMPLE BUSINESS MEANING ---\n")
print(f"{tp} employees will leave (correctly predicted).")
print(f"{tn} employees will not leave (correctly predicted).")
print(f"{fn} employees will leave but model failed to detect them.")
print(f"{fp} employees will not leave but model wrongly predicted they will leave.")


# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
from sklearn.metrics import confusion_matrix
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred)

# Convert to percentages
cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

labels = ["No Attrition", "Attrition"]

plt.figure(figsize=(7,5))
sns.heatmap(cm, 
            annot=True, 
            fmt="d", 
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels)

# Add percentage text manually
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j+0.5, i+0.7, f"{cm_percent[i,j]:.1f}%", 
                 ha="center", va="center", color="black")

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix (with %)")
plt.show()


# Feature Importance (Top 5 only)
importances = pd.Series(model.feature_importances_, index=X.columns)

top5_features = importances.sort_values(ascending=False).head(5)

print("\nTop 5 Important Features:")
print(top5_features)

# Plot Top 5 Feature Importance (Better Graph)
plt.figure(figsize=(8,5))
sns.barplot(x=top5_features.values, y=top5_features.index)
plt.xlabel("Importance Score")
plt.ylabel("Feature Name")
plt.title("Top 5 Features Affecting Employee Attrition")
plt.show()
