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


<img width="1920" height="1020" alt="Screenshot 2026-02-21 204412" src="https://github.com/user-attachments/assets/bd6ebad3-c9f2-4b50-a3e7-eb65ae84e393" />
