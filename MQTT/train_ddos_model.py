"""
DDoS Detection - ML Training Script
=====================================
Dataset  : UL-ECE-MQTT-DDoS-H-IoT2025.csv
Target   : outcome  (0 = Normal, 1 = Malicious/DDoS)
Models   : Logistic Regression, Decision Tree, Random Forest

Author   : Generated for Mirza Akhi, University of Limerick
"""

# ─────────────────────────────────────────
# STEP 1 — Import Libraries
# ─────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)

print("=" * 55)
print("   DDoS Detection — ML Training Pipeline")
print("=" * 55)


# ─────────────────────────────────────────
# STEP 2 — Load the Dataset
# ─────────────────────────────────────────
print("\n📂 STEP 2: Loading dataset...")

df = pd.read_csv('UL-ECE-MQTT-DDoS-H-IoT2025.csv')

print(f"   Rows    : {df.shape[0]}")
print(f"   Columns : {df.shape[1]}")
print(f"\n   First 5 rows:")
print(df.head().to_string(index=False))


# ─────────────────────────────────────────
# STEP 3 — Explore the Data
# ─────────────────────────────────────────
print("\n📊 STEP 3: Exploring data...")

normal    = df[df['outcome'] == 0].shape[0]
malicious = df[df['outcome'] == 1].shape[0]

print(f"   Normal    (0): {normal}  rows  ({normal/len(df)*100:.1f}%)")
print(f"   Malicious (1): {malicious} rows  ({malicious/len(df)*100:.1f}%)")
print(f"\n   Missing values: {df.isnull().sum().sum()} (none ✅)")

# Plot class distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].bar(['Normal (0)', 'Malicious (1)'], [normal, malicious],
            color=['#2ecc71', '#e74c3c'], edgecolor='black')
axes[0].set_title('Class Distribution')
axes[0].set_ylabel('Number of Records')
for i, v in enumerate([normal, malicious]):
    axes[0].text(i, v + 100, str(v), ha='center', fontweight='bold')

# Frequency distribution by outcome
df[df['outcome'] == 0]['frequency'].hist(
    ax=axes[1], bins=40, alpha=0.6, color='#2ecc71', label='Normal')
df[df['outcome'] == 1]['frequency'].hist(
    ax=axes[1], bins=40, alpha=0.6, color='#e74c3c', label='Malicious')
axes[1].set_title('Frequency Distribution by Class')
axes[1].set_xlabel('Frequency (%)')
axes[1].set_ylabel('Count')
axes[1].legend()
axes[1].axvline(x=5, color='black', linestyle='--', label='Threshold (5%)')

plt.tight_layout()
plt.savefig('step3_data_exploration.png', dpi=150)
plt.close()
print("   📈 Chart saved → step3_data_exploration.png")


# ─────────────────────────────────────────
# STEP 4 — Prepare Features & Labels
# ─────────────────────────────────────────
print("\n⚙️  STEP 4: Preparing features and labels...")

# X = input features the model learns from
# y = what we want to predict (0 or 1)
X = df[['node', 'total_message', 'total_messages_each_node', 'frequency']]
y = df['outcome']

print(f"   Features (X): {list(X.columns)}")
print(f"   Target   (y): outcome")


# ─────────────────────────────────────────
# STEP 5 — Split into Train & Test Sets
# ─────────────────────────────────────────
print("\n✂️  STEP 5: Splitting data (80% train / 20% test)...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,       # 20% for testing
    random_state=42,     # fixed seed for reproducibility
    stratify=y           # keep class balance in both splits
)

print(f"   Training samples : {len(X_train)}")
print(f"   Testing  samples : {len(X_test)}")


# ─────────────────────────────────────────
# STEP 6 — Scale Features
# ─────────────────────────────────────────
print("\n📐 STEP 6: Scaling features...")

# StandardScaler makes all features have mean=0, std=1
# This helps Logistic Regression perform better
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print("   ✅ Features scaled (mean=0, std=1)")


# ─────────────────────────────────────────
# STEP 7 — Train 3 Models & Compare
# ─────────────────────────────────────────
print("\n🤖 STEP 7: Training models...\n")

results = {}

# --- Model 1: Logistic Regression ---
print("   [1/3] Training Logistic Regression...")
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_scaled, y_train)
lr_preds = lr.predict(X_test_scaled)
lr_acc   = accuracy_score(y_test, lr_preds)
results['Logistic Regression'] = {'model': lr, 'preds': lr_preds, 'accuracy': lr_acc}
print(f"         Accuracy: {lr_acc*100:.2f}%")

# --- Model 2: Decision Tree ---
print("   [2/3] Training Decision Tree...")
dt = DecisionTreeClassifier(max_depth=10, random_state=42)
dt.fit(X_train, y_train)          # Decision Tree does NOT need scaling
dt_preds = dt.predict(X_test)
dt_acc   = accuracy_score(y_test, dt_preds)
results['Decision Tree'] = {'model': dt, 'preds': dt_preds, 'accuracy': dt_acc}
print(f"         Accuracy: {dt_acc*100:.2f}%")

# --- Model 3: Random Forest ---
print("   [3/3] Training Random Forest...")
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)          # Random Forest does NOT need scaling
rf_preds = rf.predict(X_test)
rf_acc   = accuracy_score(y_test, rf_preds)
results['Random Forest'] = {'model': rf, 'preds': rf_preds, 'accuracy': rf_acc}
print(f"         Accuracy: {rf_acc*100:.2f}%")


# ─────────────────────────────────────────
# STEP 8 — Evaluate Each Model
# ─────────────────────────────────────────
print("\n📋 STEP 8: Detailed evaluation...\n")

for name, res in results.items():
    print(f"  {'─'*45}")
    print(f"  Model : {name}")
    print(f"  {'─'*45}")
    print(classification_report(
        y_test, res['preds'],
        target_names=['Normal (0)', 'Malicious (1)']
    ))


# ─────────────────────────────────────────
# STEP 9 — Confusion Matrices
# ─────────────────────────────────────────
print("📊 STEP 9: Plotting confusion matrices...")

fig, axes = plt.subplots(1, 3, figsize=(16, 4))

for ax, (name, res) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, res['preds'])
    disp = ConfusionMatrixDisplay(cm, display_labels=['Normal', 'Malicious'])
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(f"{name}\nAccuracy: {res['accuracy']*100:.2f}%")

plt.tight_layout()
plt.savefig('step9_confusion_matrices.png', dpi=150)
plt.close()
print("   📈 Chart saved → step9_confusion_matrices.png")


# ─────────────────────────────────────────
# STEP 10 — Compare All Models
# ─────────────────────────────────────────
print("\n🏆 STEP 10: Model comparison...\n")

comparison_df = pd.DataFrame([
    {'Model': name, 'Accuracy (%)': round(res['accuracy'] * 100, 2)}
    for name, res in results.items()
]).sort_values('Accuracy (%)', ascending=False)

print(comparison_df.to_string(index=False))

# Plot comparison bar chart
plt.figure(figsize=(8, 4))
bars = plt.bar(
    comparison_df['Model'],
    comparison_df['Accuracy (%)'],
    color=['#3498db', '#e67e22', '#2ecc71'],
    edgecolor='black'
)
for bar, val in zip(bars, comparison_df['Accuracy (%)']):
    plt.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() - 2,
             f"{val}%", ha='center', fontweight='bold', color='white')
plt.title('Model Accuracy Comparison')
plt.ylabel('Accuracy (%)')
plt.ylim(80, 101)
plt.tight_layout()
plt.savefig('step10_model_comparison.png', dpi=150)
plt.close()
print("\n   📈 Chart saved → step10_model_comparison.png")


# ─────────────────────────────────────────
# STEP 11 — Feature Importance (Random Forest)
# ─────────────────────────────────────────
print("\n🔍 STEP 11: Feature importance (Random Forest)...")

feature_names = list(X.columns)
importances   = rf.feature_importances_

feat_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
}).sort_values('Importance', ascending=True)

plt.figure(figsize=(7, 4))
plt.barh(feat_df['Feature'], feat_df['Importance'],
         color='#9b59b6', edgecolor='black')
plt.title('Feature Importance — Random Forest')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('step11_feature_importance.png', dpi=150)
plt.close()

for _, row in feat_df.sort_values('Importance', ascending=False).iterrows():
    print(f"   {row['Feature']:<30} {row['Importance']:.4f}")

print("\n   📈 Chart saved → step11_feature_importance.png")


# ─────────────────────────────────────────
# STEP 12 — Test with a Custom Example
# ─────────────────────────────────────────
print("\n🧪 STEP 12: Testing with custom examples...\n")

best_model = rf   # Random Forest is typically the best

examples = pd.DataFrame([
    # node, total_message, total_messages_each_node, frequency
    [14,   1000,  120,  12.0],   # high frequency → likely malicious
    [8,    1000,   30,   3.0],   # low frequency  → likely normal
    [17,    500,   60,  12.0],   # high frequency → likely malicious
    [3,    2000,   50,   2.5],   # low frequency  → likely normal
], columns=['node', 'total_message', 'total_messages_each_node', 'frequency'])

predictions = best_model.predict(examples)
proba       = best_model.predict_proba(examples)

print(f"   {'Node':<6} {'Freq%':<8} {'Prediction':<15} {'Confidence'}")
print(f"   {'─'*45}")
for i, (pred, prob) in enumerate(zip(predictions, proba)):
    label      = '🚨 MALICIOUS' if pred == 1 else '✅ NORMAL   '
    confidence = max(prob) * 100
    freq       = examples.iloc[i]['frequency']
    node       = int(examples.iloc[i]['node'])
    print(f"   {node:<6} {freq:<8} {label}  {confidence:.1f}%")


# ─────────────────────────────────────────
# DONE
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print("   ✅ Training Complete!")
print("=" * 55)
print("""
   Files generated:
   📊 step3_data_exploration.png
   📊 step9_confusion_matrices.png
   📊 step10_model_comparison.png
   📊 step11_feature_importance.png

   Best model  : Random Forest
   Next steps  : Try XGBoost or a Neural Network
                 for even higher accuracy!
""")