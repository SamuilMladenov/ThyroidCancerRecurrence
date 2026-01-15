# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib


# Load data
data = pd.read_csv('./data/Thyroid_Diff_Ready.csv')


# Load trained model and test data
rsf = joblib.load("./model/rsf_model.pkl")
preprocessor = joblib.load("./model/preprocessor.pkl")
test_indices = joblib.load("./model/test_indices.pkl")
feature_columns = joblib.load("./model/feature_columns.pkl")

# Reconstruct the test set exactly as it was during training
df_test = data.iloc[test_indices].copy()

# Recreate X_test_proc using the saved preprocessor
X_test_proc = preprocessor.transform(df_test[feature_columns])

# Make a multiplier function so we can get better estimates of time to recurrence
def get_severity(row):
    stage_s = {"I":1, "II":2, "III":3, "IVA":4, "IVB":5}[row["stage"]]
    risk_s = {"Low":1, "Intermediate":2, "High":3}[row["risk"]]
    response_s = {
        "Excellent":1,
        "Indeterminate":2,
        "Biochemical Incomplete":3,
        "Structural Incomplete":4
    }[row["response"]]
    focality_s = {"Uni-Focal":1, "Multi-Focal":2}[row["focality"]]
    pathology_s = {
        "Micropapillary":1,
        "Papillary":2,
        "Follicular":3,
        "Hurthel cell":4
    }[row["pathology"]]
    
    # Total severity score
    return stage_s + risk_s + response_s + focality_s + pathology_s

# NOTE:
# We simulate NEW recurrence times for every Monte Carlo run.
# The model was trained on a separate simulation (Notebook 2).

def sample_time_from_severity(sev):
    if sev <= 7:
        # Low severity - late recurrence
        return np.random.uniform(60, 120)  # 5–10 years
    elif sev <= 10:
        # Medium - mid-term recurrence
        return np.random.uniform(36, 90)   # 3–7.5 years
    elif sev <= 13:
        # High - earlier recurrence
        return np.random.uniform(18, 60)   # 1.5–5 years
    else:
        # Very aggressive - early recurrence
        return np.random.uniform(6, 36)    # 0.5–3 years


# Simulate recurrence times based on severity; Non recurred are censored at 120 months
def simulate_recurrence_times(df):

    times = []

    for _, row in df.iterrows():
        if row["recurred"] == 1:
            sev = get_severity(row) 
            recur_time = sample_time_from_severity(sev)
            times.append(recur_time)
        else:
            times.append(120)  # censoring time

    return np.array(times)

# We gotta assign risk groups based on the predicted risk scores (Note: the risk in the data is different from model-predicted risk)
def assign_risk_groups(df_test, model, X_test_proc):
    risk_scores = model.predict(X_test_proc)
    df_test = df_test.copy()
    df_test["predicted_risk"] = risk_scores

    high_cut = np.percentile(risk_scores, 80)
    medium_cut = np.percentile(risk_scores, 50)

    df_test['risk_group'] = np.where(
        risk_scores >= high_cut, 'high',
        np.where(risk_scores >= medium_cut, 'medium', 'low')
    )
    return df_test

# We simulate detection based on screening intervals
def simulate_detection(time_recurred, recurred, interval_months, max_followup=120):
    scan_times = np.arange(0, max_followup + interval_months, interval_months)

    if not recurred:
        return np.nan, np.nan, len(scan_times)

    # find first scan at or after recurrence
    for i, scan_time in enumerate(scan_times):
        if scan_time >= time_recurred:
            detection_time = scan_time
            delay = detection_time - time_recurred
            n_scans = i + 1  # scans up to detection
            return detection_time, delay, n_scans

    return np.nan, np.nan, len(scan_times)

# Run risk-based policy (For high risk: every 6 months, medium: every 12 months, low: every 18 months)
def run_risk_based_policy(df_test):
    det_times, delays, scans = [], [], []

    for t_rec, rec, group in zip(
        df_test["time_recurred_months"], 
        df_test["recurred"], 
        df_test["risk_group"]
    ):
        interval = 6 if group == "high" else 12 if group == "medium" else 18
        det, delay, n_s = simulate_detection(t_rec, rec, interval)
        det_times.append(det)
        delays.append(delay)
        scans.append(n_s)

    df_test["rb_detection_time"] = det_times
    df_test["rb_detection_delay"] = delays
    df_test["rb_n_scans"] = scans
    return df_test

# Run standard policy (every 12 months)
def run_standard_policy(df_test):
    det_times, delays, scans = [], [], []

    for t_rec, rec in zip(
        df_test["time_recurred_months"], 
        df_test["recurred"]
    ):
        det, delay, n_s = simulate_detection(t_rec, rec, 12)
        det_times.append(det)
        delays.append(delay)
        scans.append(n_s)

    df_test["std_detection_time"] = det_times
    df_test["std_detection_delay"] = delays
    df_test["std_n_scans"] = scans
    return df_test


# Orchestrate one simulation run
def one_simulation_run(df_test_base, model, X_test_proc):
    df_test = df_test_base.copy()

    # 1. Simulate recurrence times
    df_test["time_recurred_months"] = simulate_recurrence_times(df_test)

    # 2. Assign model-based risk groups
    df_test = assign_risk_groups(df_test, model, X_test_proc)

    # 3. Run policies
    df_test = run_risk_based_policy(df_test)
    df_test = run_standard_policy(df_test)

    # Only recurred cases matter for delay statistics
    df_recur = df_test[df_test["recurred"] == 1]

    return {
        "rb_delay_mean": df_recur["rb_detection_delay"].mean(),
        "std_delay_mean": df_recur["std_detection_delay"].mean(),
        "rb_scans_mean": df_test["rb_n_scans"].mean(),
        "std_scans_mean": df_test["std_n_scans"].mean(),
        "rb_within_12": (df_recur["rb_detection_delay"] <= 12).mean(),
        "std_within_12": (df_recur["std_detection_delay"] <= 12).mean()
    }


if __name__ == "__main__":
    N = 20
    results = []
    
    for sim in range(N):
        out = one_simulation_run(df_test, rsf, X_test_proc)  # rsf or cox_ridge
        results.append(out)
    
    res_df = pd.DataFrame(results)
    plt.figure(figsize=(12,5))

    plt.subplot(1,2,1)
    sns.boxplot(data=res_df[["rb_delay_mean", "std_delay_mean"]])
    plt.title("Detection Delay (months)")
    plt.ylabel("Mean delay across simulations")
    plt.xticks([0,1], ["Risk-based", "Standard"])

    plt.subplot(1,2,2)
    sns.boxplot(data=res_df[["rb_scans_mean", "std_scans_mean"]])
    plt.title("Number of Scans per Patient")
    plt.ylabel("Mean scans across simulations")
    plt.xticks([0,1], ["Risk-based", "Standard"])

    plt.tight_layout()
    plt.show()


