import time
import numpy as np
import pandas as pd
import warnings
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from qiskit.circuit.library import ZZFeatureMap, PauliFeatureMap
from qiskit import transpile
from qiskit.primitives import BackendSamplerV2 
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.algorithms import QSVC
from qiskit_algorithms.state_fidelities import ComputeUncompute
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

warnings.filterwarnings('ignore')

# ---------------------------------------------------------
# 1. Selecting number of features and noise level 
# ---------------------------------------------------------
N_FEATURES = 8
NOISE_LEVEL = 0.01 

# ---------------------------------------------------------
# 2. Preparing Data  
# ---------------------------------------------------------
print("--- 1. Preparing Data ---")
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/parkinsons.data"
df = pd.read_csv(url)
X = df.drop(['name', 'status'], axis=1)
y = df['status']

# Select top 8 features to reduce dimensions
selector = SelectKBest(score_func=f_classif, k=N_FEATURES)
X_selected = selector.fit_transform(X, y)
scaler = MinMaxScaler(feature_range=(0, 1))
X_scaled = scaler.fit_transform(X_selected)

print(f"✅ Data Loaded: {N_FEATURES} Features selected.\n")

# ---------------------------------------------------------
# 3. Function to build the QSVC model
# ---------------------------------------------------------
def create_qsvc_model(map_type, noise_val):
    if map_type == 'Standard (ZZ)':
        feature_map = ZZFeatureMap(feature_dimension=N_FEATURES, reps=2, entanglement='linear')
    elif map_type == 'Proposed (Pauli)':
        feature_map = PauliFeatureMap(feature_dimension=N_FEATURES, reps=2, paulis=['Z', 'X', 'ZY'])
    
    if noise_val > 0:
        noise_model = NoiseModel()
        error_1q = depolarizing_error(noise_val, 1)
        noise_model.add_all_qubit_quantum_error(error_1q, ['u1', 'u2', 'u3', 'rz', 'sx', 'x', 'id'])
        error_2q = depolarizing_error(noise_val, 2)
        noise_model.add_all_qubit_quantum_error(error_2q, ['cx'])
        
        backend = AerSimulator(method="density_matrix", noise_model=noise_model)
    else:
        backend = AerSimulator(method="statevector")
        
    sampler = BackendSamplerV2(backend=backend)
    sampler.options.default_shots = 1024
    
    isa_feature_map = transpile(feature_map, backend, optimization_level=0)
    
    fidelity = ComputeUncompute(sampler=sampler)
    kernel = FidelityQuantumKernel(feature_map=isa_feature_map, fidelity=fidelity)
    model = QSVC(quantum_kernel=kernel)
    
    return model

# ---------------------------------------------------------
# 4. 5-Fold Cross Validation Setup
# ---------------------------------------------------------
print("--- 2. Running 5-Fold Cross Validation ---")

scenarios = [
    ("Ideal Case (No Noise)", 0.0, 'Standard (ZZ)'),
    ("Ideal Case (No Noise)", 0.0, 'Proposed (Pauli)'),
    (f"Real Case (Noise {NOISE_LEVEL*100}%)", NOISE_LEVEL, 'Standard (ZZ)'),
    (f"Real Case (Noise {NOISE_LEVEL*100}%)", NOISE_LEVEL, 'Proposed (Pauli)')
]

results = {f"{s[0]} | {s[2]}": {'acc': [], 'prec': [], 'rec': [], 'f1': [], 'time': []} for s in scenarios}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

fold = 1
for train_index, test_index in skf.split(X_scaled, y):
    print(f"\n>> Starting Fold {fold}/5...")
    X_train_fold, X_test_fold = X_scaled[train_index], X_scaled[test_index]
    y_train_fold, y_test_fold = y.iloc[train_index], y.iloc[test_index]
    
    for scenario_name, noise, map_type in scenarios:
        model_key = f"{scenario_name} | {map_type}"
        start_time = time.time()
        
        try:
            # Build the model from scratch in each fold to prevent memory interference
            model = create_qsvc_model(map_type, noise)
            model.fit(X_train_fold, y_train_fold)
            y_pred = model.predict(X_test_fold)
            
            acc = accuracy_score(y_test_fold, y_pred)
            prec = precision_score(y_test_fold, y_pred, zero_division=0)
            rec = recall_score(y_test_fold, y_pred, zero_division=0)
            f1 = f1_score(y_test_fold, y_pred, zero_division=0)
            
        except Exception as e:
            print(f"   - Error in {model_key}: {e}")
            acc, prec, rec, f1 = 0, 0, 0, 0
            
        elapsed_time = time.time() - start_time
        
        results[model_key]['acc'].append(acc)
        results[model_key]['prec'].append(prec)
        results[model_key]['rec'].append(rec)
        results[model_key]['f1'].append(f1)
        results[model_key]['time'].append(elapsed_time)
        
        print(f"   - {map_type} ({scenario_name.split(' ')[0]}) done in {elapsed_time:.1f}s")
        
    fold += 1

print("\n\n" + "="*95)
print("🌟 FINAL RESULTS (Averages over 5 Folds) 🌟")
print("="*95)
print(f"{'Scenario | Model':<45} | {'Accuracy':<8} | {'Precision':<9} | {'Recall':<8} | {'F1-Score':<8} | {'Avg Time(s)'}")
print("-" * 95)

for model_key, metrics in results.items():
    avg_acc = np.mean(metrics['acc']) * 100
    avg_prec = np.mean(metrics['prec']) * 100
    avg_rec = np.mean(metrics['rec']) * 100
    avg_f1 = np.mean(metrics['f1']) * 100
    avg_time = np.mean(metrics['time'])
    
    print(f"{model_key:<45} | {avg_acc:>7.2f}% | {avg_prec:>8.2f}% | {avg_rec:>7.2f}% | {avg_f1:>7.2f}% | {avg_time:>7.1f}")
print("="*95)