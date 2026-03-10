# Parallel Machine Learning Pipeline Optimization (CPU vs Parallel vs GPU)

This project was developed for the **Parallel and Distributed Computing (PDC)** course and demonstrates how different computing strategies impact machine learning training performance.

The objective was to minimize training time while maintaining model accuracy by comparing three implementations:

• Serial CPU execution  
• Parallel multithreaded CPU execution  
• GPU acceleration using XGBoost  

---

# Project Architecture

Pipeline stages:

1️⃣ Dataset preprocessing  
2️⃣ Serial model training (baseline)  
3️⃣ Parallel CPU training  
4️⃣ GPU accelerated training  
5️⃣ Performance comparison

---

# Dataset Processing

The dataset required preprocessing before training:

- Missing values handled using **mean imputation**
- Categorical variables encoded using **LabelEncoder**
- Features normalized using **StandardScaler**

The processed dataset is saved as:
preprocessed_data.csv


---

# Implementations

## 1. Serial Training (CPU)

Models used:

- Random Forest
- Gradient Boosting
- Support Vector Machine

Example results:


Random Forest Time: 4.5486s Accuracy: 0.5923
Gradient Boosting Time: 2.9686s Accuracy: 0.5998
SVM Time: 42.2152s Accuracy: 0.6009


---

## 2. Parallel CPU Training

Parallelization techniques:

- `n_jobs=-1` for RandomForestClassifier
- OpenMP threading in HistGradientBoostingClassifier

Example results:


Random Forest (Parallel) Time: 0.5181s
Gradient Boosting Time: 0.1107s


This achieved over **90% reduction in training time**.

---

## 3. GPU Acceleration

GPU training was implemented using **XGBoost GPU acceleration**:


tree_method='gpu_hist'


Models tested:

- XGBoost Random Forest style
- XGBoost Gradient Boosting
- XGBoost Linear (SVM style)

Example results:


XGBoost Linear (GPU) Time: 0.0842s


---

# Performance Comparison

| Implementation | Best Training Time |
|---|---|
| Serial CPU | 2.9686s |
| Parallel CPU | 0.1107s |
| GPU | 0.0842s |

Speed improvement:


Serial → Parallel: 96.27%
Serial → GPU: 97.16%


---

# Technologies Used

- Python
- Scikit-learn
- XGBoost
- GPU acceleration
- Multithreading
- Pandas
- NumPy

---

# How to Run

Install dependencies:


pip install pandas scikit-learn xgboost


Run preprocessing:


python preprocessing.py


Run models:


python serial.py
python parallel.py
python gpu.py


Run performance comparison:


python reduction.py


---

# Author

Muhammad Malik  