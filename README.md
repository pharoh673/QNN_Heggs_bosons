# Quantum Neural Networks for Higgs Boson Classification  
[Open the analysis notebook](QNN_Heggs_bosons.ipynb)

### Variational Quantum Circuits with Amplitude & Angle Encoding (Qulacs)

This repository contains a full benchmarking study of **Quantum Neural Networks (QNNs)** applied to **Higgs boson signal/background classification** using the [ATLAS Higgs Machine Learning Challenge dataset](https://opendata.cern.ch/record/328) from CERN Open Data.  
We train **Variational Quantum Circuits (VQCs)** for binary classification using both:

- **Amplitude Encoding (AENC)**  
- **Angle Encoding (ANGEC)** with RX/RZ feature loading  

All models are implemented using **Qulacs**, a fast CPU/GPU quantum simulator.

---

## 🧬 Project Motivation

The Higgs boson dataset contains collision-event features from simulated proton–proton interactions.  
Events are labeled:

- **0 → background** (non-Higgs processes)  
- **1 → signal** (Higgs boson decay events)

## Comparing the encodings

The notebook compares amplitude encoding, which stores normalized features in state amplitudes, with angle encoding, which uses features as rotation angles. Both classifiers use variational circuits simulated with Qulacs.

## 📊 Dataset Setup

We use a clean reduced subset:

- **8,000 training samples**
- **1,000 validation**
- **1,000 test**

This provides stable evaluation and keeps quantum simulation feasible.

---

## 🚀 Training Pipeline

- Numerical gradient estimation  
- Adam optimizer  
- Early stopping (patience = 4 epochs)  
- Model checkpointing (`best_model.npy`)  
- Full history tracking (loss & accuracy curves)  
- Benchmark plots & confusion matrices

All training loops include tqdm progress bars.

---

## Test accuracy by circuit size

| Qubits | Layers | Amplitude encoding | Angle encoding |
|---:|---:|---:|---:|
| 4 | 2 | 67.0% | 69.5% |
| 4 | 6 | 72.3% | 75.8% |
| 8 | 2 | 63.8% | 63.6% |
| 8 | 4 | 71.2% | 65.9% |

Angle encoding scored higher in both four-qubit comparisons. Amplitude encoding scored higher in both eight-qubit comparisons, with only 0.2 percentage points separating the models at two layers. These are individual test results. Repeated splits and training seeds would help quantify uncertainty.

## 🔍 Confusion Matrices

Confusion matrices are provided for all best-performing models:

- Amplitude 4q-L6  
- Angle 4q-L6  
- Amplitude 8q-L4  
- Angle 8q-L4  

These can be reproduced via:

```python
show_confusion("angle", 4, 6)
show_confusion("amplitude", 4, 6)
```
