# 🩺 UroTrack: Hybrid Explainable AI Framework for UTI Risk Assessment & Progression Tracking

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.6%2B-orange?logo=scikit-learn&logoColor=white)
![SHAP](https://img.shields.io/badge/Explainable%20AI-SHAP-red)
![Accuracy](https://img.shields.io/badge/Peak%20Accuracy-95.8%25-brightgreen)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

**UroTrack** is a hybrid, explainable machine learning (XAI) pipeline designed for early-stage Urinary Tract Infection (UTI) screening and longitudinal disease progression tracking. By bridging the 24–48 hour diagnostic "grey zone" between initial symptom onset and traditional urine culture confirmation, UroTrack provides a sensitive, transparent early-warning system that reduces reliance on hospital-bound Electronic Health Records (EHRs) and helps mitigate empirical antibiotic misuse.

---

## ✨ Key Features

* **Dual-Engine Hybrid Architecture:** Combines a **Symptom Risk Engine** (subjective clinical intake) and a **Lab Data Classifier** (objective urinalysis) using a clinically weighted 30:70 probabilistic ensemble.
* **Leakage-Free Clinical Data Engineering:** Purges confounding secondary diagnostic targets (e.g., *Nephritis of renal pelvis*) to prevent data leakage and ensure predictions rely strictly on authentic physiological indicators.
* **Qualitative-to-Quantitative Lab Parser:** Converts unstructured, range-bound urinalysis text (e.g., `"10-15 WBCs"`, `"Cloudy"`, `"Loaded"`) into continuous numerical vectors and standardized ordinal severity indices.
* **Imbalance & Outlier Resilience:** Handles severe class imbalance in lab pathology data via **SMOTE** (Synthetic Minority Over-sampling Technique) and mitigates extreme physiological outliers (such as urine pH variance) using **RobustScaler**.
* **Safety-First Clinical Thresholding:** Implements a conservative **25% ($T = 0.25$) clinical danger threshold** to maximize sensitivity (Recall) and minimize life-threatening False Negatives.
* **Dual Explainable AI (SHAP):** Integrates SHAP (`TreeExplainer`) and feature importance visualizations to break open the AI "black box" and highlight exact symptom and biomarker drivers (e.g., WBC, Bacteria, Urgency, Temperature).
* **Longitudinal "Infection Velocity" Tracking:** Persistently logs patient evaluations (`clinical_log.csv`) to plot dynamic disease progression trajectories ($\Delta P_{hybrid} / \Delta t$) against the 25% clinical danger zone.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[Subjective Symptoms<br/>Clinical Intake] --> B[Symptom Engine<br/>Random Forest]
    C[Objective Urinalysis<br/>Parsed & RobustScaled Data] --> D[Lab Engine<br/>SMOTE + Random Forest]
    
    B --> E["Probability Score (P_symp)"]
    D --> F["Probability Score (P_lab)"]
    
    E --> G["Hybrid Risk Ensemble<br/>0.30(P_symp) + 0.70(P_lab)"]
    F --> G
    
    G --> H[Final Diagnostic Output<br/>25% Safety Threshold]
    H --> I[SHAP Biomarker Explainability]
    H --> J[Longitudinal Infection Velocity<br/>clinical_log.csv]
```

### Hybrid Risk Formula
Because objective urinalysis provides definitive biological ground truth, the ensemble assigns a 70% weight to the lab engine and a 30% weight to the symptom engine:

$$P_{hybrid} = (0.30 \cdot P_{symp}) + (0.70 \cdot P_{lab})$$

---

## 🔬 Methodology & Data Pipeline

### 1. Datasets
* **Symptom Cohort (`UTI.csv`):** 120 patient records across 6 purified clinical symptom features (`temperature`, `nausea`, `lumbar_pain`, `urgency`, `pain`, `burning`). The confounding `nephritis` target is purged prior to training.
* **Urinalysis Lab Cohort (`urinalysis_tests.csv`):** 1,436 microscopic and chemical urinalysis records across 14 features (`Age`, `Gender`, `Color`, `Transparency`, `Glucose`, `Protein`, `pH`, `Specific Gravity`, `WBC`, `RBC`, `Epithelial Cells`, `Mucous Threads`, `Amorphous Urates`, `Bacteria`).

### 2. Custom Clinical Feature Engineering
* **Mid-Point Range Extraction:** Range-bound microscopic counts (e.g., `"10-15"`) are parsed into continuous mid-points:
  $$V_{mid} = \frac{V_{upper} + V_{lower}}{2}$$
* **Severity Ceiling:** Qualitative extremes such as `"LOADED"`, `"PLENTY"`, or `"4+"` are mapped to a fixed clinical severity ceiling ($V_{max} = 50.0$).
* **Ordinal Encoding:** Chemical and visual traits (`Color`, `Transparency`, `Bacteria`, `Protein`, etc.) are mapped to standardized ordinal severity scales (`0` to `5`).

### 3. Class Balancing & Feature Scaling
* **SMOTE:** Equalizes the heavily skewed lab dataset (1,350+ negative vs. ~80 positive cases) by generating synthetic minority instances along $k$-nearest neighbor vectors:
  $$x_{new} = x_i + \lambda \times (x_{zi} - x_i), \quad \lambda \in [0, 1]$$
* **RobustScaler:** Normalizes features using the Interquartile Range (IQR) to prevent extreme clinical outliers from distorting model weights:
  $$X_{scaled} = \frac{X - \text{median}(X)}{Q_3(X) - Q_1(X)}$$

---

## 📊 Experimental Results & Benchmarking

### Model Comparison (Lab Data Engine)
| Model | Accuracy | Macro F1-Score |
| :--- | :---: | :---: |
| **Random Forest (Winner)** | **95.8%** | **0.789** |
| Support Vector Machine (SVM) | 88.2% | 0.653 |
| Logistic Regression (L2) | 86.1% | 0.639 |

*Note: The purified Symptom Engine (Random Forest with balanced class weights) achieved **100.0% accuracy** on the held-out test split.*

### Clinical Safety Threshold Calibration
In medical screening, a **False Negative** (missing an active infection) carries significantly higher risk than a False Positive. Lowering the decision threshold from $T = 0.50$ to $T = 0.25$ yielded a **33% relative increase in UTI-Positive Recall**:

| Decision Threshold | Overall Accuracy | UTI-Positive Recall | Clinical Role |
| :--- | :---: | :---: | :--- |
| Standard ($T = 0.50$) | **95.8%** | 0.45 | High-precision baseline |
| **Tuned Safety ($T = 0.25$)** | **92.0%** | **0.60** | **High-sensitivity early-warning filter** |

---

## 🚦 Multi-Level Clinical Risk Stratification

| Hybrid Risk Score ($P_{hybrid}$) | Alert Level | Recommended Clinical Action |
| :---: | :---: | :--- |
| **$0\% - 24.9\%$** | 🟢 **LOW** | Normal profile; standard hydration recommended. |
| **$25.0\% - 49.9\%$** | 🟡 **MODERATE** | Early warning; minor biomarker elevation—monitor closely. |
| **$50.0\% - 74.9\%$** | 🟠 **HIGH** | Probable infection; flag for physician review. |
| **$\ge 75.0\%$** | 🔴 **VERY HIGH** | Critical risk; immediate clinical intervention recommended. |

---

## 🚀 Getting Started

### Prerequisites
* Python 3.10 or higher
* Jupyter Notebook / JupyterLab

### Installation
1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/UroTrack.git
   cd UroTrack
   ```

2. **Install dependencies:**
   ```bash
   pip install pandas numpy scikit-learn imbalanced-learn shap matplotlib seaborn
   ```

3. **Prepare the datasets:**
   Ensure `UTI.csv` and `urinalysis_tests.csv` are placed in the root directory of the project.

4. **Run the pipeline:**
   Launch Jupyter and execute the cells sequentially:
   ```bash
   jupyter notebook UroTrack_Pipeline.ipynb
   ```

---

## 📁 Project Structure

```text
UroTrack/
├── UroTrack_Pipeline.ipynb     # Complete end-to-end ML, EDA, XAI, and Simulator notebook
├── UTI.csv                     # Subjective symptom cohort dataset
├── urinalysis_tests.csv        # Objective microscopic & chemical urinalysis dataset
├── clinical_log.csv            # Auto-generated longitudinal patient risk log
├── smote_balance.png           # Saved class-balancing comparison visualization
└── README.md                   # Project documentation
```

---

## 🔮 Future Scope

1. **Multi-Center Outpatient Validation:** Expanding clinical validation across larger, noisier outpatient cohorts to distinguish UTIs from overlapping conditions (e.g., pelvic inflammation).
2. **mHealth Application Deployment:** Packaging the Python inference engine into a lightweight mobile health app with direct patient symptom logging and secure pathology lab API integration.
3. **Privacy-Preserving Federated Learning:** Implementing decentralized training architectures to comply with HIPAA and GDPR without exposing raw patient data.

---

## 👥 Authors & Acknowledgments

Developed at the **Department of Computer Science and Engineering, Dayananda Sagar University, Bengaluru, India**:
* **Ibrahim Sharif**
* **Prajwal Sindagi**
* **Arpita Paria**
* **Nandini K**
* **Mala B A**
* **Mohammed Afshan**

---

## ⚠️ Medical Disclaimer

*UroTrack is a research prototype developed for educational and early-stage clinical decision support purposes. It is **not** a certified medical device and should not be used as a substitute for professional medical advice, diagnosis, or laboratory urine culture confirmation.*