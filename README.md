# Security Incident Risk Prediction Using PySpark

> Security Operations Centers drown in thousands of alerts a day, and most of them are noise. This project builds a cloud-scale machine learning pipeline that scores Microsoft security alerts by risk, so analysts can focus on the threats that actually matter.

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![Apache Spark](https://img.shields.io/badge/Apache%20Spark-MLlib-E25A1C?logo=apachespark&logoColor=white)
![PySpark](https://img.shields.io/badge/PySpark-Distributed%20ML-orange)
![Google Colab](https://img.shields.io/badge/Google%20Colab-Cloud-F9AB00?logo=googlecolab&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-success)

---

## Overview

Modern enterprises face an avalanche of security alerts, and analysts suffer from "alert fatigue," a state of exhaustion caused by an overwhelming volume of mostly low-priority or false alerts. When real threats are buried in noise, they get missed.

This project tackles the alert overload problem by training a machine learning classifier that predicts the triage severity of Microsoft security alerts and produces an intuitive 0 to 100 threat score for prioritization. The whole pipeline runs on Apache Spark (PySpark MLlib) in Google Colab, so it scales to hundreds of thousands of records efficiently.

---

## Highlights

- **Cloud-scale pipeline** built with PySpark MLlib on Google Colab
- **Large real-world dataset** of Microsoft Defender alerts, sampled to roughly 475,842 records via stratified 5% sampling
- **Multi-class classifier** that labels alerts as True Positive (TP), Benign Positive (BP), or False Positive (FP)
- **Threat scoring engine** that converts model probabilities into a 0 to 100 risk gauge for analysts
- **Imbalance-aware training** using class weighting so rare true threats are not overshadowed
- **Actionable results:** more than 60% of real threats (TP recall of 0.617) were correctly identified

---

## Problem and Goal

SOCs handle thousands of alerts daily, and Microsoft reports that only about 16 to 23% of incidents are true positives, roughly 50% are benign positives, and the rest are false positives. A naive model that always predicts the majority class could look accurate on paper while missing real attacks.

The goal of this project was to prioritize likely true positives and de-prioritize benign and false positives, giving analysts a ranked shortlist of what to investigate first.

---

## Dataset

The [Microsoft Security Incident Prediction dataset](https://www.kaggle.com/datasets/Microsoft/microsoft-security-incident-prediction) from Kaggle was used. It contains real-world alerts from Microsoft Defender tools across thousands of organizations, structured into three hierarchies: evidence, alerts, and incidents. The raw data spans 13M+ evidence items linked to roughly 1.6M alerts and about 1M annotated incidents.

For feasibility in Google Colab, a stratified 5% sample (about 475k alerts) was used, preserving the original class proportions. Retained categorical fields included:

| Field | Description |
|---|---|
| **IncidentGrade** | Target label: TP, BP, FP, or Unknown |
| **AlertTitle** | High-level alert description |
| **Category** | Alert category (for example malware, phishing) |
| **EntityType** | The entity involved (IP address, user account, file, and so on) |

High-cardinality identifiers (incident ID, alert ID, org ID) and low-value fields (file hashes, URLs) were excluded because they do not generalize well.

> Note: the dataset is hosted on Kaggle and is not included in this repository. Download it from the link above to reproduce the work.

---

## Tech Stack

`Python` · `PySpark` · `Apache Spark MLlib` · `Google Colab` · `Matplotlib` · `Pandas`

---

## Pipeline

```
Load Data -> Preprocess & Encode -> Assemble Features -> Stratified Split -> Weighted Logistic Regression -> Threat Scoring -> Prioritized Alerts
```

The methodology had three main phases: data pre-processing and feature engineering, model training with PySpark MLlib, and threat score computation to turn probabilities into an actionable risk scale.

### 1. Preprocessing and feature engineering

- **Missing values:** a small number of records with missing `AlertTitle` or `Category` were filled with the placeholder "Unknown" so they stay represented as valid categories.
- **Feature selection and encoding:** high-level features (`AlertTitle`, `Category`, `EntityType`) were kept and encoded with PySpark's `StringIndexer`. High-cardinality identifiers and raw artifacts were dropped.
- **Vector assembly:** indexed features were combined into a single feature vector with Spark's `VectorAssembler`.
- **Imbalance-aware splitting:** an 80/20 train/test split, stratified on `IncidentGrade` to preserve TP/BP/FP proportions.
- **Class weighting:** weights inversely proportional to class frequency were applied so minority classes (especially TP) were not overshadowed.

### 2. Modeling

A multinomial **Logistic Regression** classifier was trained in PySpark MLlib. It was chosen for interpretability, computational efficiency in a distributed environment, and its probabilistic outputs, which feed directly into threat scoring. Tree-based models such as Random Forest were tested but did not improve accuracy on the sample, so the final experiments focused on Logistic Regression.

### 3. Threat scoring

The model outputs a probability vector of the form [P(FP), P(BP), P(TP)] for each alert. The True Positive probability P(TP) is scaled to a 0 to 100 range:

```
Threat Score = 100 * P(TP)
```

An alert predicted with P(TP) = 0.85 gets a threat score of 85. This gives analysts a continuous, rankable, and thresholdable measure of risk instead of a flat class label.

---

## Exploratory Data Analysis

**Class distribution.** Benign Positive and False Positive alerts far outnumber True Positives, confirming the class imbalance that shaped the training strategy.

![Class Distribution](images/class_distribution.png)

**Top categories.** Alerts spanned malware execution, suspicious logins, phishing, and unauthorized access, with some categories skewing more toward true positives than others.

![Top 15 Categories](images/top_categories.png)

**Top entity types.** IP addresses and user accounts were the most common entities, followed by emails, files, and device processes.

![Top 15 Entity Types](images/top_entity_types.png)

---

## Results

The Logistic Regression model was evaluated on the 20% hold-out test split. It reached moderate overall accuracy, but the more useful story is in the per-class recall, which is what matters for catching real threats.

| Metric | Score |
|---|---|
| Accuracy | 0.506 |
| Precision | 0.555 |
| Recall | 0.506 |
| F1 Score | 0.526 |

**Per-class recall:**

| Class | Recall | Interpretation |
|---|---|---|
| True Positive (TP) | 0.617 | More than 60% of real threats correctly caught |
| Benign Positive (BP) | 0.508 | Balanced performance |
| False Positive (FP) | 0.313 | Hardest class; FP alerts are diverse and inconsistent |
| Unknown | 0.777 | Classified most reliably |

Class weighting measurably improved TP recall compared to an unweighted model. In the confusion matrix, most FP errors were mislabeled as BP, which is far less costly than misclassifying a real threat (TP) as a false positive.

---

## Threat Score Distribution

Scaling TP probabilities into a 0 to 100 score shows most alerts falling in the low-to-middle range, with a distinct high-confidence tail above 70. This naturally separates alerts into low, medium, and high-risk buckets.

![Threat Score Histogram](images/threat_score_histogram.png)

**Threshold analysis:**

- About **16%** of alerts scored 50 or higher, a manageable shortlist for investigation
- Only **7%** scored 70 or higher, the most critical set with minimal noise
- About **2%** exceeded 90, corresponding to very high-confidence true positives

The top-ranked alerts by threat score belonged mostly to high-impact categories such as Execution and Lateral Movement on IoT devices, which is exactly what a SOC analyst would want surfaced first.

---

## Key Takeaways

- **Prioritization beats raw accuracy for SOC work.** Moderate accuracy (about 51%) still translated into a tool that catches over 60% of true threats and ranks them by urgency.
- **Class weighting is essential on imbalanced security data.** Without it, rare true positives get drowned out by the benign and false positive majority.
- **A continuous threat score is more actionable than a class label.** Analysts can set thresholds (for example, review everything above 70) and work a ranked queue instead of a flat list.
- **Logistic Regression is a strong, interpretable baseline at scale**, and PySpark makes the pipeline ready to grow to the full dataset.

---

## Future Work

- Expand beyond the 5% sample to the full dataset using cloud-scale Spark clusters
- Hyperparameter optimization for Logistic Regression
- Experiment with Gradient Boosted Trees and deep learning models
- Integrate with real-time SOC workflows and calibrate threat scores against organizational risk metrics

---

## Repository Structure

```
security-incident-risk-prediction/
├── README.md
├── Security_Incident_Risk_Project_Code      # Full PySpark pipeline
├── Security_Incident_Risk_Project_Report    # Written project report
└── images/                                  # EDA and results charts
    ├── class_distribution.png
    ├── top_categories.png
    ├── top_entity_types.png
    └── threat_score_histogram.png
```

---

## How to Run

The notebook is designed for Google Colab, which provides a ready PySpark environment.

1. Download the dataset from the [Kaggle link](https://www.kaggle.com/datasets/Microsoft/microsoft-security-incident-prediction) above.
2. Open `Security_Incident_Risk_Project_Code.ipynb` in Google Colab.
3. Install PySpark in the first cell if needed:
   ```python
   !pip install pyspark
   ```
4. Update the dataset path in the notebook to point to your uploaded file, then run all cells.

---

## Author

**Sublalakshmi Ramasundaram**
College of Computing and Informatics, Drexel University

---

## Note

This project uses a sampled dataset for academic purposes. Results are intended to demonstrate an alert-prioritization approach and should be validated further before use in a production security environment.
