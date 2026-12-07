import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt


# Load and prepare
df = pd.read_csv("data_analytics_students.csv")
df["works_parttime"] = (df["works_parttime"].str.strip().str.lower() == "yes").astype(int)

features = ["age", "study_hours", "attendance_pct", "previous_grade", "works_parttime"]
X, y = df[features], df["final_grade"]
 
# Cap Linear Regression prediction to 100
# Without cap some predictions go over 100
class CappedLinearRegression(LinearRegression):
    def predict(self, X):
        return np.clip(super().predict(X), None, 100)

# Models
# Simple Imputer fills missing values with median
models = {
    "Linear Regression": Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", CappedLinearRegression()),
    ]),
    "Random Forest": Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=0)),
    ]),
}

# 5-fold cross-validation
cv = KFold(n_splits=5, shuffle=True, random_state=0)
rows = []
for name, pipe in models.items():
    res = cross_validate(pipe, X, y, cv=cv, scoring={
        "r2": "r2",
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
    })
    rows.append({"Model": name,
                 "R2": res["test_r2"].mean(),
                 "RMSE": -res["test_rmse"].mean(),
                 "MAE": -res["test_mae"].mean()})
print("5-fold cross-validation")
print(pd.DataFrame(rows).round(3).to_string(index=False))
print(f"Baseline RMSE (always predict the mean): {y.std():.3f}\n")

# Train Test Split (75/25 split)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)
print("Test set")
for name, pipe in models.items():
    pipe.fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    print(f"{name:18s} R2={r2_score(y_te, pred):.3f}"
          f"RMSE={np.sqrt(mean_squared_error(y_te, pred)):.3f}"
          f"MAE={mean_absolute_error(y_te, pred):.3f}")

# Feature Ranking
# Random Forest built in importance
# Linear Regression change in grade per standard deviation of feature
lin = models["Linear Regression"].named_steps["model"]
rf = models["Random Forest"].named_steps["model"]
summary = pd.DataFrame({
    "LinReg std. coefficient": lin.coef_,   
    "RF importance": rf.feature_importances_,
}, index=features).sort_values("RF importance", ascending=False)
print("\nFeature Importance")
print(summary.round(3))


# Split students into 4 equal groups 25% each by predicted grade
# Group 1 is bottom 25%
# Group 4 is top 25%
labels = ["Group 1", "Group 2", "Group 3", "Group 4"]
def quartile_groups(values):
    return pd.qcut(pd.Series(values).rank(method="first"), 4, labels=labels)


#  Quartile of each student based on final_grade
actual_group = quartile_groups(y.to_numpy())

# Results dataframe
results = df[["student_id", "study_hours", "attendance_pct", "previous_grade",
              "works_parttime", "final_grade"]].copy()
results["actual_group"] = actual_group

for name, pipe in models.items():
    # Cross validation predictions
    oof_pred = cross_val_predict(pipe, X, y, cv=cv)

    key = "linear" if name == "Linear Regression" else "random"

    # Quartile of each student based on predicted final_grade
    # Add predicted grade and predicted group to results dataframe
    pred_group = quartile_groups(oof_pred)
    results[f"{key}_pred_grade"] = oof_pred.round(1)
    results[f"{key}_pred_group"] = pred_group

    # Confusion matrix
    print(f"\n{name}: predicted group vs actual group (rows = actual)")
    print(pd.crosstab(actual_group, pred_group, rownames=["actual"], colnames=["predicted"]))

    # Exact match of predicted and acutal
    # Check how many predicted are in or one group away from actual group
    exact = (actual_group == pred_group).mean()
    within1 = (abs(actual_group.cat.codes - pred_group.cat.codes) <= 1).mean()
    print(f"Exact group match: {exact:.1%} | Within one group: {within1:.1%}")

# Save results dataframe as a csv file
results.sort_values("linear_pred_grade").to_csv("student_predicted_groups.csv", index=False)
print("\nSaved student_predicted_groups.csv")

# Plot predicted vs actual and residuals 
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

for col, (name, pipe) in enumerate(models.items()):
    pred = cross_val_predict(pipe, X, y, cv=cv)
    resid = y - pred
    rmse = np.sqrt(mean_squared_error(y, pred))
    r2 = r2_score(y, pred)

    # Row 1: predicted vs actual
    ax = axes[0, col]
    ax.scatter(y, pred, alpha=0.6, color="tab:blue")
    ax.plot([45, 105], [45, 105], "k--", lw=1)
    ax.set(xlabel="Actual final_grade", ylabel="Predicted final_grade",
           title=f"{name}: predicted vs actual\nR2 = {r2:.3f}, RMSE = {rmse:.2f}")

    # Row 2: residuals vs predicted
    ax = axes[1, col]
    ax.scatter(pred, resid, alpha=0.6)
    ax.axhline(0, color="k", lw=1)
    ax.set(xlabel="Predicted final_grade", ylabel="Residual (actual - predicted)",
           title=f"{name}: residuals")

plt.tight_layout()
plt.savefig("data_visuals.png", dpi=150)
print("Saved data_visuals.png")
plt.close()