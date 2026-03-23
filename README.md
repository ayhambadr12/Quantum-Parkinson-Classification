# Quantum Kernel Classification of Parkinson's Disease

> **Note:** This repository contains the official source code for the paper *"Quantum Kernel Classification of Parkinson's Disease: A Comparative Study of Pauli Feature Maps Under Depolarising Noise"*. 

## Overview
This repository provides the implementation of a Quantum Support Vector Classifier (QSVC) applied to the UCI Parkinson's Disease dataset. It compares the standard `ZZFeatureMap` baseline against our proposed `PauliFeatureMap (Z, X, ZY)` under both ideal statevector simulation and realistic 1% depolarising noise using IBM's Qiskit.

### Key Contributions:
* Implementation of a custom `PauliFeatureMap` with cross-axis ZY interactions.
* 5-fold stratified cross-validation pipeline for biomedical data.
* Noise simulation utilizing Qiskit Aer's `density_matrix` method.

## Requirements
To run this code, you will need Python 3.8+ and the following dependencies:

```bash
pip install qiskit qiskit-machine-learning qiskit-aer scikit-learn pandas numpy
```
## Results
Below is the output of the 5-fold cross-validation pipeline, demonstrating the 100% recall achieved by the proposed PauliFeatureMap under depolarising noise:
> **Note:** Execution may take a few hours depending on your CPU, as quantum density matrix simulation under noise scales as O(4^n)"*. 

<img width="1920" height="1020" alt="Screenshot 2026-02-21 204412" src="https://github.com/user-attachments/assets/99eb43b2-dc8e-47e1-a864-7b06b1a05f69" />
