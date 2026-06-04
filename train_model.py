import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

sns.set_style('whitegrid')

print("Loading dataset...")
try:
    df = pd.read_csv('https://raw.githubusercontent.com/Sakshi2k/Social_Network_Ads/refs/heads/master/Social_Network_Ads.csv')
    print('Loaded Social Network Ads dataset successfully.')
except:
    df = pd.read_csv('https://huggingface.co/datasets/Rodrigopiva/Social_Network_Ads.csv/resolve/main/Social_Network_Ads.csv')
    print('Fallback: Loaded from HuggingFace.')

print("\nFirst 5 rows:")
print(df.head())
print("\nDataset Info:")
df.info()
print("\nStatistical Summary:")
print(df.describe())
print(f"\nDataset Shape: {df.shape}")

print("\nMissing values per column:")
missing = df.isnull().sum()
print(missing)
if missing.sum() > 0:
    df.dropna(inplace=True)
    print(f'Dropped {missing.sum()} rows with missing values.')
else:
    print('No missing values found.')

print("\nBefore encoding Gender:")
print(df['Gender'].value_counts())
le = LabelEncoder()
df['Gender'] = le.fit_transform(df['Gender'])
print("\nAfter encoding Gender:")
print(df['Gender'].value_counts())
print(f"Mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")

print("\nGenerating EDA plots...")
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x='Purchased', palette='viridis')
plt.title('Count Plot of Target Variable (Purchased)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('static/countplot_purchased.png')
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(data=df, x='Age', bins=25, kde=True, color='#6c3fb5', ax=axes[0])
axes[0].set_title('Distribution of Age', fontsize=14, fontweight='bold')
sns.histplot(data=df, x='EstimatedSalary', bins=25, kde=True, color='#8b5cf6', ax=axes[1])
axes[1].set_title('Distribution of Estimated Salary', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('static/histograms.png')
plt.close()

plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x='Purchased', y='Age', palette='Set2')
plt.title('Age vs Purchased', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('static/boxplot_age.png')
plt.close()

plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x='Purchased', y='EstimatedSalary', palette='Set2')
plt.title('Estimated Salary vs Purchased', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('static/boxplot_salary.png')
plt.close()

plt.figure(figsize=(8, 6))
corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', linewidths=1, square=True)
plt.title('Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('static/heatmap.png')
plt.close()

sns.pairplot(df, hue='Purchased', palette='viridis', diag_kind='kde')
plt.suptitle('Pairplot Colored by Purchased', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('static/pairplot.png')
plt.close()

print("Splitting data...")
X = df[['Age', 'Gender', 'EstimatedSalary']]
y = df['Purchased']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f'Training set: {X_train.shape[0]} samples, Test set: {X_test.shape[0]} samples')

print("Scaling features...")
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[['Age', 'EstimatedSalary']] = scaler.fit_transform(X_train[['Age', 'EstimatedSalary']])
X_test_scaled[['Age', 'EstimatedSalary']] = scaler.transform(X_test[['Age', 'EstimatedSalary']])

print("Training Logistic Regression...")
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_test_scaled)

print("Training Decision Tree...")
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train_scaled, y_train)
y_pred_dt = dt.predict(X_test_scaled)

print("Training Random Forest...")
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train_scaled, y_train)
y_pred_rf = rf.predict(X_test_scaled)

models = {
    'Logistic Regression': y_pred_lr,
    'Decision Tree': y_pred_dt,
    'Random Forest': y_pred_rf
}

results = []
trained = {'Logistic Regression': lr, 'Decision Tree': dt, 'Random Forest': rf}

for name, y_pred in models.items():
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    results.append({'Model': name, 'Accuracy': round(acc, 4), 'Precision': round(prec, 4),
                    'Recall': round(rec, 4), 'F1 Score': round(f1, 4)})
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Not Purchased', 'Purchased'],
                yticklabels=['Not Purchased', 'Purchased'])
    plt.title(f'Confusion Matrix — {name}', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'static/cm_{name.replace(" ", "_").lower()}.png')
    plt.close()

results_df = pd.DataFrame(results)
print("\n" + "="*70)
print("MODEL COMPARISON TABLE")
print("="*70)
print(results_df.to_string(index=False))

best_model_name = results_df.loc[results_df['F1 Score'].idxmax(), 'Model']
best_f1 = results_df['F1 Score'].max()
print(f"\nBest Model: {best_model_name} with F1 Score = {best_f1}")

best_model = trained[best_model_name]
pickle.dump(best_model, open('model.pkl', 'wb'))
pickle.dump(le, open('label_encoder.pkl', 'wb'))
pickle.dump(scaler, open('scaler.pkl', 'wb'))
print(f"\nSaved {best_model_name} as model.pkl")
print("Saved label_encoder.pkl")
print("Saved scaler.pkl")
print("\nAll files saved. Ready to run Flask app!")
