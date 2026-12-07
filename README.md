# CAP6768 Student Performance Prediction

**Course:** CAP6768 Data Analytics, Fall 2026
**Team:** Yordanos Alemu, Alan Davis, Shashank Dontireddy, Lindsey Modling
**Dataset:** Option 2, Student Performance (200 students)

## Overview

`project.py` predicts students' final grades from study habits and background information using two regression models, Linear Regression and Random Forest. It evaluates both models, ranks the importance of each predictor, and compares predicted and actual student performance groups (quartiles). The goal is to show whether predicted grades can help identify students who may benefit from additional academic support.

## Requirements

- Python 3.8 or newer
- numpy
- pandas
- scikit-learn
- matplotlib

Install the packages with:

```bash
pip install numpy pandas scikit-learn matplotlib
```

## Input Data

The script reads `data_analytics_students.csv`, which must be in the same folder as `project.py`. The file needs these columns:

| Column | Description |
|---|---|
| `student_id` | Unique student identifier (not used as a predictor) |
| `age` | Student's age |
| `study_hours` | Hours spent studying per week |
| `attendance_pct` | Percentage of classes attended |
| `previous_grade` | Previous academic grade (5 values are missing) |
| `works_parttime` | Yes/No, converted to 1/0 by the script |
| `final_grade` | Final grade (target variable) |
| `passed` | Pass/fail status (not used, because it is derived from `final_grade`) |

## How to Run

```bash
python project.py
```
