## these all are the outputs we got, also pasted them in report

#=== Serial Training (CPU) ===
#Random Forest        Time: 4.5486s  Accuracy: 0.5923
#Gradient Boosting    Time: 2.9686s  Accuracy: 0.5998
#SVM                  Time: 42.2152s  Accuracy: 0.6009




#=== Parallel Training (CPU) ===
#Random Forest (Parallel)  Time: 0.5181s  Accuracy: 0.5930
#Gradient Boosting         Time: 0.1107s  Accuracy: 0.6009
#SVM                       Time: 41.8355s  Accuracy: 0.6009



#=== XGBoost Models with GPU Acceleration ===
#Model                               Training Time (s) Accuracy
#XGBoost - Random Forest Style       3.7697          0.5489
#XGBoost - Gradient Boosting         0.2075          0.5974
#XGBoost - Linear (SVM Style)        0.0842          0.6009



# Training times in seconds
serial_times = [4.5486, 2.9686, 42.2152]
parallel_times = [0.5181, 0.1107, 41.8355]
gpu_times = [3.7697, 0.2075, 0.0842]

# Minimum times
min_serial = min(serial_times)
min_parallel = min(parallel_times)
min_gpu = min(gpu_times)

# Calculate reduction percentages
reduction_parallel = ((min_serial - min_parallel) / min_serial) * 100
reduction_gpu = ((min_serial - min_gpu) / min_serial) * 100

# Display results
print("=== Time Reduction Results ===")
print(f"Smallest Serial Time: {min_serial:.4f}s")
print(f"Smallest Parallel Time: {min_parallel:.4f}s")
print(f"Smallest GPU Time: {min_gpu:.4f}s")
print(f"\nTime Reduction (Serial → Parallel): {reduction_parallel:.2f}%")
print(f"Time Reduction (CPU(Serial) → GPU): {reduction_gpu:.2f}%")
