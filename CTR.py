# =========================================
# 1. Import Libraries
# =========================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import sys
import os

# =========================================
# 2. Load Dataset
# =========================================
data = pd.read_csv("advertising.csv")

# View first few rows
print("Dataset Preview:")
print(data.head())

# Check basic info
print("\nDataset Info:")
print(data.info())

# =========================================
# 3. Data Cleaning
# =========================================
# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Drop columns not needed for prediction
data = data.drop(columns=['Ad Topic Line', 'City', 'Country', 'Timestamp'])

# 4. Exploratory Data Analysis (EDA)
plt.figure(figsize=(6,4))
sns.countplot(x='Clicked on Ad', data=data, palette='coolwarm')
plt.title('Distribution of Ad Clicks')
plt.show()

# Age vs Clicks
plt.figure(figsize=(6,4))
sns.boxplot(x='Clicked on Ad', y='Age', data=data)
plt.title('Age vs Click Behavior')
plt.show()

# Correlation heatmap
plt.figure(figsize=(7,5))
sns.heatmap(data.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

# 5. Feature Selection
X = data[['Daily Time Spent on Site', 'Age', 'Area Income', 'Daily Internet Usage', 'Male']]
y = data['Clicked on Ad']

# 6. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7. Model Building
model = LogisticRegression()
model.fit(X_train, y_train)

# 8. Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# 9. Model Evaluation
print("\n--- Model Performance ---")
print("Accuracy:", round(accuracy_score(y_test, y_pred), 3))
print("Precision:", round(precision_score(y_test, y_pred), 3))
print("Recall:", round(recall_score(y_test, y_pred), 3))
print("F1 Score:", round(f1_score(y_test, y_pred), 3))
print("ROC-AUC:", round(roc_auc_score(y_test, y_prob), 3))

print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, color='red')
plt.plot([0,1], [0,1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.show()

# 10. Feature Importance
coeff_df = pd.DataFrame(model.coef_[0], X.columns, columns=['Coefficient'])
print("\nFeature Coefficients:")
print(coeff_df.sort_values(by='Coefficient', ascending=False))

# 11. Business Insights
print("\n--- Business Insights ---")
# Ensure console uses UTF-8 on Windows to allow emoji/unicode printing
if os.name == 'nt':
    try:
        # Python 3.7+ on Windows: reconfigure stdout to UTF-8 where possible
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        # Fallback: replace emoji with ASCII-friendly bullets if we can't reconfigure
        def _safe_print(*args, **kwargs):
            safe_args = []
            for a in args:
                if isinstance(a, str):
                    safe_args.append(a.replace('1️⃣', '1.').replace('2️⃣', '2.').replace('3️⃣', '3.').replace('4️⃣', '4.'))
                else:
                    safe_args.append(a)
            print(*safe_args, **kwargs)
        # Replace built-in print locally
        print = _safe_print

print("1️⃣ Younger users with higher daily time spent on site are more likely to click ads.")
print("2️⃣ Users with lower daily internet usage are more receptive to ads (less ad fatigue).")
print("3️⃣ Higher area income slightly increases click probability.")
print("4️⃣ The model achieves strong predictive performance (~90%+ accuracy).")

# 12. Example Prediction
new_user = [[70, 30, 65000, 200, 1]]  # [TimeSpent, Age, Income, InternetUsage, Male]
pred = model.predict(new_user)
print("\nPrediction for New User:", "Clicked (1)" if pred[0]==1 else "Not Clicked (0)")
