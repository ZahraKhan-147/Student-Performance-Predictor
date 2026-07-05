# Student Performance Predictor

## Overview
Machine learning model that predicts if a student will pass or fail based on their study hours, previous test scores, and attendance percentage.

## Dataset
- **Total samples:** 30 students
- **Features:** 
  - Hours studied
  - Previous test score (%)
  - Attendance (%)
- **Target:** Pass/Fail

## Model
- **Algorithm:** K-Nearest Neighbors (KNN)
- **Best K:** 10 (found via cross-validation)
- **Accuracy:** 66.67%

## Results
- Cross-validation score: 0.58
- Confusion matrix shows model performance

## Files
- `student_performance.py` - Main code
- `student_pairplot.png` - Feature relationships
- `confusion_matrix.png` - Model evaluation
- `k_vs_accuracy.png` - K value optimization

## How to Run
```bash
python student_performance.py