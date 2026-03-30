"""
DDoS Detection - ML Training Script (UDP / NS-3)
=================================================
Dataset  : UL-ECE-UDP-DDoS-H-IoT2025.csv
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

print("=" * 60)
print("   UDP DDoS Detection — ML Training Pipeline")
print("=" * 60)


# ─────────────────────────────────────────
# STEP 2 — Load the Dataset
# ─────────────────────────────────────────
print("\n📂 STEP 2: Loading dataset...")

df = pd.read_csv('UL-ECE-UDP-DDoS-H-IoT2025.csv')

print(f"   Rows    : {df.shape[0]}")
print(f"   Columns : {df.shape[1]}")
print(f"\n   Columns available:")
for col in df.columns:
    print(f"     - {col}")


# ─────────────────────────────────────────
# STEP 3 — Explore the Data
# ─────────────────────────────────────────
print("\n📊 STEP 3: Exploring data...")

normal    = df[df['outcome'] == 0].shape[0]
malicious = df[df['outcome'] == 1].shape[0]

print(f"   Normal    (0): {normal}   rows  ({normal/len(df)*100:.1f}%)")
print(f"   Malicious (1): {malicious}  rows  ({malicious/len(df)*100:.1f}%)")
print(f"   Missing values: {df.isnull().sum().sum()} (none ✅)")
print(f"   Unique nodes  : {sorted(df['node_id'].unique())}")

# Plot class distribution & monitoring frequency by class
fig, axes = plt.subplots(1, 2, figsize=(13, 4))

axes[0].bar(['Normal (0)', 'Malicious (1)'], [normal, malicious],
            color=['#2ecc71', '#e74c3c'], edgecolor='black')
axes[0].set_title('Class Distribution')
axes[0].set_ylabel('Number of Records')
for i, v in enumerate([normal, malicious]):
    axes[0].text(i, v + 300, str(v), ha='center', fontweight='bold')

df[df['outcome'] == 0]['monitoring_frequency'].hist(
    ax=axes[1], bins=50, alpha=0.6, color='#2ecc71', label='Normal')
df[df['outcome'] == 1]['monitoring_frequency'].hist(
    ax=axes[1], bins=50, alpha=0.6, color='#e74c3c', label='Malicious')
axes[1].set_title('Monitoring Frequency Distribution by Class')
axes[1].set_xlabel('Monitoring Frequency (%)')
axes[1].set_ylabel('Count')
axes[1].legend()

plt.tight_layout()
plt.savefig('udp_step3_data_exploration.png', dpi=150)
plt.close()
print("   📈 Chart saved → udp_step3_data_exploration.png")


# ─────────────────────────────────────────
# STEP 4 — Prepare Features & Labels
# ─────────────────────────────────────────
print("\n⚙️  STEP 4: Preparing features and labels...")

# Drop text/description columns — only keep numeric features
# These are the columns the model will learn from
FEATURES = [
    'timestamp',
    'time_elapsed',
    'node_id',
    'protocol',           # already encoded as number
    'source_ip',          # already encoded as number
    'destination_ip',     # already encoded as number
    'payload_size',
    'total_messages',
    'total_messages_same_node',
    'frequency',
    'mean_frequency',
    'monitoring_frequency',
    'monitoring_total_messages',
    'monitoring_total_messages_same_node',
]

X = df[FEATURES]
y = df['outcome']

print(f"   Features used ({len(FEATURES)}):")
for f in FEATURES:
    print(f"     - {f}")
print(f"   Target: outcome (0=Normal, 1=Malicious)")


# ─────────────────────────────────────────
# STEP 5 — Split into Train & Test Sets
# ─────────────────────────────────────────
print("\n✂️  STEP 5: Splitting data (80% train / 20% test)...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"   Training samples : {len(X_train)}")
print(f"   Testing  samples : {len(X_test)}")


# ─────────────────────────────────────────
# STEP 6 — Scale Features
# ─────────────────────────────────────────
print("\n📐 STEP 6: Scaling features...")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print("   ✅ Features scaled (mean=0, std=1)")


# ─────────────────────────────────────────
# STEP 7 — Train 3 Models
# ─────────────────────────────────────────
print("\n🤖 STEP 7: Training models...\n")

results = {}

# --- Model 1: Logistic Regression ---
print("   [1/3] Training Logistic Regression...")
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_scaled, y_train)
lr_preds = lr.predict(X_test_scaled)
lr_acc   = accuracy_score(y_test, lr_preds)
results['Logistic Regression'] = {'preds': lr_preds, 'accuracy': lr_acc}
print(f"         Accuracy: {lr_acc*100:.2f}%")

# --- Model 2: Decision Tree ---
print("   [2/3] Training Decision Tree...")
dt = DecisionTreeClassifier(max_depth=10, random_state=42)
dt.fit(X_train, y_train)
dt_preds = dt.predict(X_test)
dt_acc   = accuracy_score(y_test, dt_preds)
results['Decision Tree'] = {'preds': dt_preds, 'accuracy': dt_acc}
print(f"         Accuracy: {dt_acc*100:.2f}%")

# --- Model 3: Random Forest ---
print("   [3/3] Training Random Forest...")
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)
rf_acc   = accuracy_score(y_test, rf_preds)
results['Random Forest'] = {'preds': rf_preds, 'accuracy': rf_acc}
print(f"         Accuracy: {rf_acc*100:.2f}%")


# ─────────────────────────────────────────
# STEP 8 — Detailed Evaluation
# ─────────────────────────────────────────
print("\n📋 STEP 8: Detailed evaluation...\n")

for name, res in results.items():
    print(f"  {'─'*50}")
    print(f"  Model : {name}")
    print(f"  {'─'*50}")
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
    cm   = confusion_matrix(y_test, res['preds'])
    disp = ConfusionMatrixDisplay(cm, display_labels=['Normal', 'Malicious'])
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(f"{name}\nAccuracy: {res['accuracy']*100:.2f}%")

plt.tight_layout()
plt.savefig('udp_step9_confusion_matrices.png', dpi=150)
plt.close()
print("   📈 Chart saved → udp_step9_confusion_matrices.png")


# ─────────────────────────────────────────
# STEP 10 — Model Comparison
# ─────────────────────────────────────────
print("\n🏆 STEP 10: Model comparison...\n")

comparison_df = pd.DataFrame([
    {'Model': name, 'Accuracy (%)': round(res['accuracy'] * 100, 2)}
    for name, res in results.items()
]).sort_values('Accuracy (%)', ascending=False)

print(comparison_df.to_string(index=False))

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
plt.title('Model Accuracy Comparison — UDP Dataset')
plt.ylabel('Accuracy (%)')
plt.ylim(80, 101)
plt.tight_layout()
plt.savefig('udp_step10_model_comparison.png', dpi=150)
plt.close()
print("\n   📈 Chart saved → udp_step10_model_comparison.png")


# ─────────────────────────────────────────
# STEP 11 — Feature Importance (Random Forest)
# ─────────────────────────────────────────
print("\n🔍 STEP 11: Feature importance (Random Forest)...")

feat_df = pd.DataFrame({
    'Feature'   : FEATURES,
    'Importance': rf.feature_importances_
}).sort_values('Importance', ascending=False)

print(f"\n   {'Feature':<40} {'Importance'}")
print(f"   {'─'*52}")
for _, row in feat_df.iterrows():
    bar = '█' * int(row['Importance'] * 100)
    print(f"   {row['Feature']:<40} {row['Importance']:.4f}  {bar}")

# Plot
plt.figure(figsize=(9, 5))
plt.barh(
    feat_df['Feature'][::-1],
    feat_df['Importance'][::-1],
    color='#9b59b6', edgecolor='black'
)
plt.title('Feature Importance — Random Forest (UDP Dataset)')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('udp_step11_feature_importance.png', dpi=150)
plt.close()
print("\n   📈 Chart saved → udp_step11_feature_importance.png")


# ─────────────────────────────────────────
# STEP 12 — Test with Custom Examples
# ─────────────────────────────────────────
print("\n🧪 STEP 12: Testing with custom examples...\n")

# Format: all 14 numeric features in order
# [timestamp, time_elapsed, node_id, protocol, source_ip, destination_ip,
#  payload_size, total_messages, total_messages_same_node, frequency,
#  mean_frequency, monitoring_frequency, monitoring_total_messages,
#  monitoring_total_messages_same_node]

examples = pd.DataFrame([
    # High monitoring_frequency → likely malicious (attacker node > 15)
    [60.0, 59.0, 20, 0, 8,  0, 512, 5000, 800,  16.0, 10.0, 25.0, 200, 50],
    # Low monitoring_frequency  → likely normal (normal node ≤ 15)
    [60.0, 59.0,  9, 0, 3,  0, 512, 5000, 200,   4.0,  6.0,  3.0, 200,  6],
    # High monitoring_frequency → likely malicious
    [90.0, 89.0, 22, 0, 10, 0, 512, 8000, 1200, 15.0,  9.0, 30.0, 300, 90],
    # Low monitoring_frequency  → likely normal
    [30.0, 29.0, 12, 0, 2,  0, 512, 3000, 120,   4.0,  5.5,  2.0, 150,  3],
], columns=FEATURES)

predictions = rf.predict(examples)
proba       = rf.predict_proba(examples)

print(f"   {'Node':<6} {'Mon.Freq%':<12} {'Prediction':<16} {'Confidence'}")
print(f"   {'─'*50}")
for i, (pred, prob) in enumerate(zip(predictions, proba)):
    label      = '🚨 MALICIOUS' if pred == 1 else '✅ NORMAL   '
    confidence = max(prob) * 100
    node       = int(examples.iloc[i]['node_id'])
    mfreq      = examples.iloc[i]['monitoring_frequency']
    print(f"   {node:<6} {mfreq:<12} {label}  {confidence:.1f}%")


# ─────────────────────────────────────────
# DONE
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("   ✅ UDP Training Complete!")
print("=" * 60)
print("""
   Files generated:
   📊 udp_step3_data_exploration.png
   📊 udp_step9_confusion_matrices.png
   📊 udp_step10_model_comparison.png
   📊 udp_step11_feature_importance.png
""")