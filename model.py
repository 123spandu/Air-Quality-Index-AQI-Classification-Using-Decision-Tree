import pandas as pd
import math
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from google.colab import files
files.upload()

# =====================================================
# 1. Load Dataset
# =====================================================
df = pd.read_csv("city_day.csv")

# =====================================================
# 2. Select Relevant Columns
# =====================================================
df = df[['PM2.5', 'PM10', 'NO2', 'CO', 'AQI_Bucket']]

# =====================================================
# 3. Handle Missing Values
# =====================================================
num_cols = ['PM2.5', 'PM10', 'NO2', 'CO']
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

df['AQI_Bucket'] = df['AQI_Bucket'].fillna(df['AQI_Bucket'].mode()[0])

# =====================================================
# 4. IQR OUTLIER DETECTION (PM2.5)
# =====================================================
Q1 = df['PM2.5'].quantile(0.25)
Q3 = df['PM2.5'].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outlier_mask = (df['PM2.5'] < lower_bound) | (df['PM2.5'] > upper_bound)
num_outliers = outlier_mask.sum()

print("PM2.5 IQR Lower Bound:", lower_bound)
print("PM2.5 IQR Upper Bound:", upper_bound)
print("Number of PM2.5 outliers:", num_outliers)

# =====================================================
# 5. OUTLIER TREATMENT (IQR CAPPING)
# =====================================================
df.loc[df['PM2.5'] < lower_bound, 'PM2.5'] = lower_bound
df.loc[df['PM2.5'] > upper_bound, 'PM2.5'] = upper_bound

# =====================================================
# 6. AQI Simplification (Binary)
# =====================================================
def simplify_aqi_binary(aqi):
    if aqi in ['Good', 'Satisfactory', 'Moderate']:
        return 'Low'
    else:
        return 'High'

df['AQI_Class'] = df['AQI_Bucket'].apply(simplify_aqi_binary)
df.drop('AQI_Bucket', axis=1, inplace=True)

# =====================================================
# 7. AQI Distribution
# =====================================================
df['AQI_Class'].value_counts().plot(kind='bar')
plt.title("AQI Class Distribution (Low vs High)")
plt.xlabel("AQI Class")
plt.ylabel("Count")
plt.show()

# =====================================================
# 8. Train–Test Split
# =====================================================
from sklearn.model_selection import train_test_split

train_df, test_df = train_test_split(
    df,
    test_size=0.3,
    random_state=42,
    stratify=df['AQI_Class']
)

# =====================================================
# 9. Entropy & Gini (Manual)
# =====================================================
def entropy(labels):
    total = len(labels)
    ent = 0
    for cls in labels.unique():
        p = len(labels[labels == cls]) / total
        ent -= p * math.log2(p)
    return ent

def gini(labels):
    total = len(labels)
    g = 1
    for cls in labels.unique():
        p = len(labels[labels == cls]) / total
        g -= p ** 2
    return g

# =====================================================
# ✅ MATHEMATICS INNOVATION 1:
# Entropy Reduction (Uncertainty Reduction)
# =====================================================
parent_entropy = entropy(df['AQI_Class'])
print("\nParent Entropy (Before Split):", parent_entropy)

# =====================================================
# 10. Information Gain & Threshold Search
# =====================================================
def information_gain(df, feature, threshold):
    parent_entropy = entropy(df['AQI_Class'])
    left = df[df[feature] <= threshold]
    right = df[df[feature] > threshold]

    if len(left) == 0 or len(right) == 0:
        return 0

    total = len(df)
    child_entropy = (
        (len(left)/total) * entropy(left['AQI_Class']) +
        (len(right)/total) * entropy(right['AQI_Class'])
    )

    return parent_entropy - child_entropy

def find_best_threshold(df, feature):
    best_t, best_ig = None, -1
    for t in sorted(df[feature].unique())[::100]:
        ig = information_gain(df, feature, t)
        if ig > best_ig:
            best_t, best_ig = t, ig
    return best_t, best_ig

features = ['PM2.5', 'PM10', 'NO2', 'CO']

# =====================================================
# 11. Threshold Optimization Plot (PM2.5)
# =====================================================
thresholds = sorted(df['PM2.5'].unique())[::100]
ig_vals = [information_gain(df, 'PM2.5', t) for t in thresholds]

# =====================================================
# ✅ MATHEMATICS INNOVATION 2:
# Best Threshold = Optimization (Argmax)
# =====================================================
best_index = np.argmax(ig_vals)
best_threshold = thresholds[best_index]

print("Best Threshold for PM2.5 (t*):", best_threshold)

plt.plot(thresholds, ig_vals)
plt.axvline(best_threshold, linestyle="--")
plt.xlabel("PM2.5 Threshold")
plt.ylabel("Information Gain")
plt.title("Best Threshold Found Mathematically (Optimization)")
plt.show()

# =====================================================
# ✅ MATHEMATICS INNOVATION 3:
# Hybrid Criterion = 0.5 Entropy + 0.5 Gini
# =====================================================
def hybrid_impurity(labels, alpha=0.5):
    return alpha * entropy(labels) + (1-alpha) * gini(labels)

def hybrid_gain(df, feature, threshold, alpha=0.5):
    parent = hybrid_impurity(df['AQI_Class'], alpha)

    left = df[df[feature] <= threshold]
    right = df[df[feature] > threshold]

    if len(left) == 0 or len(right) == 0:
        return 0

    total = len(df)

    child = (len(left)/total)*hybrid_impurity(left['AQI_Class'], alpha) + \
            (len(right)/total)*hybrid_impurity(right['AQI_Class'], alpha)

    return parent - child

print("\nHybrid Impurity Example (PM2.5 split):",
      hybrid_gain(df, 'PM2.5', best_threshold))

# =====================================================
# 13. Manual Decision Tree (Entropy)
# =====================================================
def should_stop(labels, epsilon=0.1, min_samples=50):
    return entropy(labels) <= epsilon or len(labels) <= min_samples

def build_tree(df, depth=0, max_depth=3):
    if should_stop(df['AQI_Class']) or depth == max_depth:
        return df['AQI_Class'].mode()[0]

    best_feature, best_t, best_ig = None, None, -1
    for f in features:
        t, ig = find_best_threshold(df, f)
        if ig > best_ig:
            best_feature, best_t, best_ig = f, t, ig

    left = df[df[best_feature] <= best_t]
    right = df[df[best_feature] > best_t]

    return {
        'feature': best_feature,
        'threshold': best_t,
        'left': build_tree(left, depth+1, max_depth),
        'right': build_tree(right, depth+1, max_depth)
    }

tree = build_tree(train_df)
print("\nManual Tree Structure:", tree)

# =====================================================
# 14. Prediction & Evaluation
# =====================================================
def predict(tree, row):
    if not isinstance(tree, dict):
        return tree
    return predict(tree['left'], row) if row[tree['feature']] <= tree['threshold'] else predict(tree['right'], row)

train_df['Predicted'] = train_df.apply(lambda r: predict(tree, r), axis=1)
test_df['Predicted'] = test_df.apply(lambda r: predict(tree, r), axis=1)

train_accuracy = np.mean(train_df['AQI_Class'] == train_df['Predicted'])
test_accuracy = np.mean(test_df['AQI_Class'] == test_df['Predicted'])

print("\nManual Tree Training Accuracy:", train_accuracy)
print("Manual Tree Testing Accuracy :", test_accuracy)

# =====================================================
# Confusion Matrix (Test)
# =====================================================
classes = ['Low', 'High']
confusion = {c:{c2:0 for c2 in classes} for c in classes}

for _, row in test_df.iterrows():
    confusion[row['AQI_Class']][row['Predicted']] += 1

confusion_df = pd.DataFrame(confusion)
print("\nConfusion Matrix:")
print(confusion_df)

# =====================================================
# 15. Precision & Recall
# =====================================================
for cls in classes:
    TP = confusion[cls][cls]
    FP = sum(confusion[c][cls] for c in classes if c != cls)
    FN = sum(confusion[cls][c] for c in classes if c != cls)

    precision = TP / (TP + FP) if TP + FP else 0
    recall = TP / (TP + FN) if TP + FN else 0

    print(f"{cls} -> Precision: {precision:.3f}, Recall: {recall:.3f}")

# =====================================================
# 16. Feature Contribution (Information Gain)
# =====================================================
feature_ig = {}
for f in features:
    ig_list = [information_gain(df, f, t) for t in sorted(df[f].unique())[::100]]
    feature_ig[f] = max(ig_list)

pd.Series(feature_ig).plot(kind='bar')
plt.title("Feature Contribution Based on Information Gain")
plt.ylabel("Max IG")
plt.show()

# =====================================================
# 17. Boxplot (After Outlier Treatment)
# =====================================================
sns.boxplot(x='AQI_Class', y='PM2.5', data=df)
plt.title("PM2.5 Distribution After IQR Outlier Treatment")
plt.show()

# =====================================================
# 18. Decision Tree Plotting (Entropy vs Gini)
# =====================================================
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder

X = df[['PM2.5','PM10','NO2','CO']]
le = LabelEncoder()
y = le.fit_transform(df['AQI_Class'])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

dt_entropy = DecisionTreeClassifier(criterion='entropy', max_depth=3, random_state=42)
dt_entropy.fit(X_train, y_train)

dt_gini = DecisionTreeClassifier(criterion='gini', max_depth=3, random_state=42)
dt_gini.fit(X_train, y_train)

print("\nSklearn Entropy Train Accuracy:", dt_entropy.score(X_train, y_train))
print("Sklearn Entropy Test Accuracy :", dt_entropy.score(X_test, y_test))

print("\nSklearn Gini Train Accuracy:", dt_gini.score(X_train, y_train))
print("Sklearn Gini Test Accuracy :", dt_gini.score(X_test, y_test))

plt.figure(figsize=(22,10))
plot_tree(dt_entropy, feature_names=X.columns, class_names=le.classes_, filled=True)
plt.title("Decision Tree using Entropy")
plt.show()

plt.figure(figsize=(22,10))
plot_tree(dt_gini, feature_names=X.columns, class_names=le.classes_, filled=True)
plt.title("Decision Tree using Gini")
plt.show()
