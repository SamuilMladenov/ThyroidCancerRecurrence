# 1. Research Questions
Which survival analysis approach (CoxPH model vs RSF model)provides the most
reliable estimates of recurrence risk for thyroid cancer patients, and what effect does a
risk-based checkup schedule have on early detection of cancer?
# 2. Experiment
This project explores recurrence risk prediction in differentiated thyroid cancer using survival analysis. Because the original dataset lacks time-to-recurrence information, a recurrence simulation was designed based on clinical risk factors. Two survival models - Cox Proportional Hazards and Random Survival Forest - are compared, and the better-performing model is used to simulate risk-based follow-up schedules for earlier detection.
## Data Description
The data set represents Thyroid Cancer patients’ clinicopathologic features. The data set was
collected over a duration of 15 years, and each patient was followed for at least 10 years.  

The dataset was acquired from the UC Irvine Machine Learning Repository:
https://archive.ics.uci.edu/dataset/915/differentiated+thyroid+cancer+recurrence


Since the data had no description, and some features can be hard to deduce, here is a description of the data made by me:  
-  Age - Age of patient
- Gender - Biological gender of the patient
- Smoking - whether the patient is smoking or not
- Hx Smoking - history of smoking
- Hx Radiotherapy - history of radiotherapy
- Thyroid Function - Is the thyroid functioning well
- Physical Examination - What the physical exam showed
- Adenopathy - Whether there is a swelling of lymph nodes
- Pathology - What is the exact diagnosis/type og thyroid cancer
- Focality - Focality of the tumor/s. Uni-focal means one tumor. Multi-focal means multiple
- Risk - Qualitative description of risk
- T - size of the tumor and any spread of cancer into nearby tissue
- N - spread of cancer to nearby lymph nodes
- M - metastasis
- Stage - Stage of cancer
- Response - qualitative description of the response to treatment
- Recurred - Whether the cancer recurred or not  

## Evaluation Metrics
To compare the performance of the Cox model and the Random Survival Forest, I used three
standard survival evaluation metrics: the Concordance Index (C-index), time-dependent
AUC, and the Integrated Brier Score (IBS). While the C-index and IBS were straightforward
to compute and interpret, calculating a reliable time-dependent AUC posed difficulties given
the structure of the dataset and the limited timeframe of the project. With only one month to
produce a full comparison, I focused primarily on the C-index and IBS, as they provided
stable and well-established measures of ranking performance and survival probability
accuracy. These metrics allowed for a consistent and meaningful comparison between the two
models despite the challenges associated with the AUC. Here are the results: 
| Model        | C-Index           | AUC  |IBS|
| ------------- |:-------------:|:-----:|-----:|
| Cox PH  | 0.9288  | 0.964 |0.0428|
| RSF      | 0.9456  |  0.976  |0.0436|


Based on these results, I decided to use the Random Survival Forest model for the next stage of my project.  

## Risk-Based Checkup Schema
To generate individualized follow-up recommendations, I developed a risk-based checkup schema that is based on the risk scores that the model outputs. Disclaimer: The risk labels are different from the ones in the original dataset, and they mean a different thing. The checkup
schema is high risk – checkup every 6 months; medium risk -12 months; low risk – 18 months.  

To evaluate how well the models support follow-up planning, I repeatedly reassigned each patient to a predicted recurrence month using the trained model outputs and the risk-based adjustment schema. For every patient, I then simulated a sequence of checkup visits, occurring at the interval recommended by their risk score, and identified the first visit at
which recurrence would be detected. By comparing the simulated detection month with the simulated recurrence month, I computed the difference between recurrence timing and the earliest plausible clinical detection point. I then compare those statistics to the same checkup
simulation, but this time with the general 12-month checkups. This allows us to quantify how early or late follow-up strategies would identify recurrence relative to the model’s expectations. Here are the results from a simulation in which recurrence months were reassigned 20 times, showing the detection timing and number of scans required under both
follow-up schemas:

![Results Screenshot](./results/results.jpg)

# 3. Conclusions
Both models show great results, but they are also a bit unrealistic. Such high values show us
that the dataset is too small, and we are seeing a bit of an overfit.  

The risk-based checkup policy shows that it helps spot a cancer recurrence earlier than the
12-month policy. It also shows that the number of scans done on average is lower with the
risk-based policy in comparison with the normal 12-month policy.

# 4. How To Run the Code

## Env. setup 

This project is written in Python and relies on common data science and survival analysis libraries.  

First, clone the repository:
```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
```

Create and activate a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate      # On macOS/Linux
venv\Scripts\activate         # On Windows
```

Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Running the Recurrence and Checkup Simulation

The main simulation logic is implemented in simulation.py.
This script:

- simulates recurrence times,

- applies survival model risk predictions,

- compares risk-based follow-up schedules against a standard 12-month checkup policy.

To run the simulation:
```bash
python simulation.py
```

The script will output summary statistics comparing detection timing and the number of follow-up scans under different checkup strategies.

## Notebooks
The `notebooks/` directory contains exploratory and modeling notebooks:

- `01_data_preparation.ipynb` – data cleaning, preprocessing, and feature engineering

- `02_modeling_and_evaluation.ipynb` – survival model training (CoxPH and RSF) and performance evaluation

These notebooks are **not required** to run the simulation but are provided for transparency, experimentation, and reproducibility.

# 5. References 

- Borzooei, S., Briganti, G., Golparian, M. et al. Machine learning for risk stratification of thyroid cancer patients: a 15-year cohort study. Eur Arch Otorhinolaryngol 281, 2095–2104 (2024). https://doi.org/10.1007/s00405-023-08299-w
