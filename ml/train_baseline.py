import pandas as pd
import numpy as np
import glob
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

# 1. Identify dataset files
data_files = sorted(glob.glob("data/raw_ornl/*.csv"))
if not data_files:
    raise FileNotFoundError("No CSV files found in data/raw_ornl/! Please check your dataset path.")

selected_file = data_files[0]
print(f"Loading primary dataset: {selected_file}")
df = pd.read_csv(selected_file)

# 2. Preprocess: Clean missing and infinite values
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.fillna(0, inplace=True)

# 3. Separate features and target
X = df.drop(columns=['marker'])
y = df['marker']

# 4. Stratified 70/30 train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

# 5. Initialize lightweight models
models = {
    "Decision Tree": DecisionTreeClassifier(max_depth=12, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
}

# 6. Train and calculate quantitative metrics
print("\n" + "="*70)
print(f"BASELINE CLASSIFICATION METRICS ON {os.path.basename(selected_file)}")
print("="*70)

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, average='weighted', zero_division=0)
    rec = recall_score(y_test, preds, average='weighted', zero_division=0)
    f1 = f1_score(y_test, preds, average='weighted', zero_division=0)
    cm = confusion_matrix(y_test, preds)
    
    # Calculate False Alarm Rate (FAR)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        far = (fp / (fp + tn)) * 100 if (fp + tn) > 0 else 0.0
    else:
        # Multiclass FAR: average false positive rate across classes
        fp = cm.sum(axis=0) - np.diag(cm)
        fn = cm.sum(axis=1) - np.diag(cm)
        tp = np.diag(cm)
        tn = cm.sum() - (fp + fn + tp)
        far = np.mean(fp / (fp + tn)) * 100
        
    print(f"\nModel: {name}")
    print(f"  Overall Accuracy : {acc * 100:.2f}%")
    print(f"  Precision        : {prec * 100:.2f}%")
    print(f"  Recall           : {rec * 100:.2f}%")
    print(f"  F1-Score         : {f1 * 100:.2f}%")
    print(f"  False Alarm Rate : {far:.2f}%")
    print("\nConfusion Matrix:")
    print(cm)

print("\n" + "="*70)
