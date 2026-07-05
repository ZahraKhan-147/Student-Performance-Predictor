"""
STUDENT PERFORMANCE PREDICTOR
Predict if a student will pass or fail based on study hours, 
previous scores, and attendance using K-Nearest Neighbors
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score

print("=" * 60)
print("STUDENT PERFORMANCE PREDICTOR")
print("=" * 60)

# Create dataset
print("\nCreating dataset...")

data = {
    'hours_studied': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                      1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5,
                      0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    
    'previous_score': [40, 50, 45, 55, 60, 65, 70, 75, 80, 85,
                       42, 52, 48, 58, 62, 68, 72, 78, 82, 88,
                       30, 35, 40, 45, 50, 55, 60, 65, 70, 75],
    
    'attendance': [60, 65, 70, 75, 80, 85, 90, 92, 95, 98,
                   62, 68, 72, 78, 82, 86, 91, 93, 96, 99,
                   50, 55, 60, 65, 70, 75, 80, 85, 88, 90],
    
    'passed': ['No']*10 + ['Yes']*10 + ['No']*5 + ['Yes']*5
}

df = pd.DataFrame(data)
print(f"Dataset created with {len(df)} students")

# Explore data
print("\nFirst 10 students:")
print(df.head(10))

print("\nClass Distribution:")
print(df['passed'].value_counts())

print("\nSummary Statistics:")
print(df.describe())

# Visualize data
print("\nCreating visualizations...")

plt.figure(figsize=(10, 6))
sns.pairplot(df, hue='passed', vars=['hours_studied', 'previous_score', 'attendance'])
plt.suptitle('Student Data - Pass vs Fail', y=1.02)
plt.savefig('student_pairplot.png')
print("Saved: student_pairplot.png")

# Prepare data
print("\nPreparing data for training...")

X = df[['hours_studied', 'previous_score', 'attendance']].values
y = df['passed'].values

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Features scaled successfully!")

# Train KNN classifier
print("\nTraining KNN classifier...")

knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train_scaled, y_train)

print("Model trained successfully!")

# Make predictions
y_pred = knn.predict(X_test_scaled)

print("\nSample predictions:")
for i in range(min(5, len(y_test))):
    print(f"  Student {i+1}: Actual: {y_test[i]}, Predicted: {y_pred[i]}")

# Evaluate model
print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(f"              Predicted")
print(f"              No   Yes")
print(f"Actual No    {cm[0][0]:3d}  {cm[0][1]:3d}")
print(f"       Yes   {cm[1][0]:3d}  {cm[1][1]:3d}")

# Confusion matrix visualization
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No', 'Yes'],
            yticklabels=['No', 'Yes'])
plt.title('Confusion Matrix - Student Performance')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('confusion_matrix.png')
print("Saved: confusion_matrix.png")

# Find best K value
print("\n" + "=" * 60)
print("FINDING BEST K VALUE")
print("=" * 60)

k_values = range(1, 11)
cv_scores = []

for k in k_values:
    knn_cv = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn_cv, X_train_scaled, y_train, cv=5)
    cv_scores.append(scores.mean())

best_k = k_values[np.argmax(cv_scores)]
best_score = max(cv_scores)

print(f"\nBest K value: {best_k}")
print(f"Best cross-validation score: {best_score:.4f}")

plt.figure(figsize=(10, 6))
plt.plot(k_values, cv_scores, marker='o', linestyle='-', color='b')
plt.xlabel('K Value')
plt.ylabel('Cross-Validation Accuracy')
plt.title('K Value vs Accuracy')
plt.grid(True)
plt.axvline(x=best_k, color='r', linestyle='--', label=f'Best K = {best_k}')
plt.legend()
plt.savefig('k_vs_accuracy.png')
print("Saved: k_vs_accuracy.png")

# Retrain with best K
print("\n" + "=" * 60)
print(f"RETRAINING WITH K = {best_k}")
print("=" * 60)

knn_best = KNeighborsClassifier(n_neighbors=best_k)
knn_best.fit(X_train_scaled, y_train)
y_pred_best = knn_best.predict(X_test_scaled)

accuracy_best = accuracy_score(y_test, y_pred_best)
print(f"Accuracy with K={best_k}: {accuracy_best * 100:.2f}%")

# Test with new students
print("\n" + "=" * 60)
print("PREDICTING FOR NEW STUDENTS")
print("=" * 60)

new_students = [
    [2, 35, 55],
    [7, 75, 90],
    [4, 50, 65],
]

new_students_scaled = scaler.transform(new_students)
predictions = knn_best.predict(new_students_scaled)

print("\nNew Student Predictions:")
for i, student in enumerate(new_students):
    result = "PASS" if predictions[i] == 'Yes' else "FAIL"
    print(f"\nStudent {i+1}:")
    print(f"  Hours studied: {student[0]}")
    print(f"  Previous score: {student[1]}%")
    print(f"  Attendance: {student[2]}%")
    print(f"  Result: {result}")

# Summary
print("\n" + "=" * 60)
print("PROJECT COMPLETE")
print("=" * 60)

print(f"""
PROJECT SUMMARY
-----------------------------
Dataset: Student Performance (30 samples)
Features: Study hours, Previous score, Attendance
Model: K-Nearest Neighbors
Best K: {best_k}
Accuracy: {accuracy_best * 100:.2f}%

Files Generated:
  - student_pairplot.png
  - confusion_matrix.png
  - k_vs_accuracy.png
""")