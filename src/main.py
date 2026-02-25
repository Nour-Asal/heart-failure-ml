# ============================================================
# 0️⃣ Required Libraries
# ============================================================
# Data processing and analysis
import pandas as pd
import numpy as np

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Machine learning models and utilities
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

# ============================================================
# 🔰 Function: Print Model Results
# ============================================================
# Calculates Accuracy, Recall, and F1-Score for each model
def print_results(model_name, y_test, y_pred):
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    recall = cm[1,1] / (cm[1,1] + cm[1,0])
    f1 = f1_score(y_test, y_pred)

    print("\n============================================")
    print(f"📌 RESULTS AND METRICS ({model_name})")
    print("============================================")
    print(f"Accuracy : {acc:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-Score : {f1:.4f}")
    print("============================================")

    return acc, recall, f1

# ============================================================
# 1️⃣ Load Dataset
# ============================================================
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
csv_path = os.path.join(BASE_DIR, "data", "heart_failure_clinical_records_dataset.csv")

df = pd.read_csv(csv_path)

# Preview data and check missing values
print(df.head())
print(df.isnull().sum())

# ============================================================
# 2️⃣ Data Cleaning
# ============================================================
# Fill numerical columns with mean, categorical with mode
for col in df.columns:
    if df[col].dtype in ['int64', 'float64']:
        df[col] = df[col].fillna(df[col].mean())
    else:
        df[col] = df[col].fillna(df[col].mode()[0])

# ============================================================
# 3️⃣ Feature / Target Split
# ============================================================
X = df.drop("DEATH_EVENT", axis=1)   # Features
y = df["DEATH_EVENT"]                # Target variable

# ============================================================
# 4️⃣ Train–Test Split
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ============================================================
# 5️⃣ Decision Tree
# ============================================================
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)

dt_acc, dt_recall, dt_f1 = print_results(
    "Decision Tree", y_test, y_pred_dt
)

# ============================================================
# 6️⃣ Random Forest
# ============================================================
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

rf_acc, rf_recall, rf_f1 = print_results(
    "Random Forest", y_test, y_pred_rf
)

# ============================================================
# 7️⃣ Logistic Regression
# ============================================================
# Logistic Regression requires feature scaling
scaler_lr = StandardScaler()

X_train_scaled = scaler_lr.fit_transform(X_train)
X_test_scaled = scaler_lr.transform(X_test)

lr = LogisticRegression(max_iter=2000)
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_test_scaled)

lr_acc, lr_recall, lr_f1 = print_results(
    "Logistic Regression", y_test, y_pred_lr
)

# ============================================================
# 8️⃣ Model Comparison Table
# ============================================================
results_df = pd.DataFrame({
    "Model": ["Decision Tree", "Random Forest", "Logistic Regression"],
    "Accuracy": [dt_acc, rf_acc, lr_acc],
    "Recall": [dt_recall, rf_recall, lr_recall],
    "F1-Score": [dt_f1, rf_f1, lr_f1]
})

print("\n📊 MODEL PERFORMANCE TABLE\n")
print(results_df.round(3))

# ============================================================
# 9️⃣ K-Means Clustering
# ============================================================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=2, random_state=42)
df["CLUSTER"] = kmeans.fit_predict(X_scaled)

# ============================================================
# 🔟 VISUALIZATIONS
# ============================================================

# Distribution of death events
plt.figure(figsize=(6,4))
sns.countplot(data=df, x="DEATH_EVENT")
plt.title("Distribution of Death Events")
plt.show()

# Age vs death event
plt.figure(figsize=(6,4))
sns.boxplot(data=df, x="DEATH_EVENT", y="age")
plt.title("Age vs Death Event")
plt.show()

# Random Forest feature importance
feat_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf.feature_importances_
}).sort_values(by="Importance", ascending=False)

plt.figure(figsize=(8,5))
sns.barplot(data=feat_df, x="Importance", y="Feature")
plt.title("Random Forest Feature Importance")
plt.show()

# Random Forest confusion matrix
cm = confusion_matrix(y_test, y_pred_rf)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Random Forest Confusion Matrix")
plt.show()

# ============================================================
# ✅ Combined Metrics Chart
# ============================================================
results_long = pd.melt(
    results_df,
    id_vars="Model",
    value_vars=["Accuracy", "Recall", "F1-Score"],
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(8,5))
sns.barplot(data=results_long, x="Model", y="Score", hue="Metric")
plt.title("Model Performance Comparison")
plt.ylim(0,1)
plt.ylabel("Score")
plt.xlabel("Model")
plt.legend(title="Metric")
plt.show()

# K-Means cluster visualization
plt.figure(figsize=(6,4))
sns.scatterplot(
    data=df,
    x="ejection_fraction",
    y="serum_creatinine",
    hue="CLUSTER",
    palette="Set1"
)
plt.title("K-Means Clustering")
plt.show()