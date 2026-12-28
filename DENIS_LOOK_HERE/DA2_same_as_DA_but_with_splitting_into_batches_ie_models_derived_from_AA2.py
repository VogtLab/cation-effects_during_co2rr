"""
This code lets you find at a specific time point what the feature importance is.
This code works with the version from AA2_predicting_every_peak_b..., which divided the datasets into batches where you went from lower overpotential to higher one
The time series is recreated per segments, where each segment is reconstructed using the corresponding batch used in AA2
You can either choose yourself which peaks to analyze or let it calculate the error between prediction and real data and select automatically which spikes to take


things to change: if __name__ == "__main__":
    # Configuration - UPDATE THESE PATHS FOR YOUR BATCH-TRAINED MODELS
    csv_path = '/Users/danielsinausia/Documents/Experiments/DS_00145/Reconstruction_based_on_CO_peak_in_eigenspectra/1-15/1101_to_3999/1-15_withoutbackground_correction_integrated_areas.csv'
    model_path = '/Users/danielsinausia/Documents/Paper Cations/LSTM/1-15_08_splitinbatchessothatyouonlyaccountforthetransitionfromlessnegativetomorenegativeoverpotentials/peak_Mean_3520/LSTM_model_Mean_3520.pt'
    
    TIME_CONVERSION_FACTOR = 1.1  # Each index represents 1.1 seconds of real time
    
    # FOR BATCH-COMPATIBLE MODELS:
    cation_name = 'Na_raw_08' # to change
    all_cations = ['Li_raw_08', 'Na_raw_08', 'K_raw_08', 'Cs_raw_08'] 

(!) Notice that if I am using a model such as 1-15_Na_08_ instead of 1-15_08_, then I need to change all_cations = ['Li_raw_08', 'Na_raw_08', 'K_raw_08', 'Cs_raw_08']  to all_cations = ['Na_raw_08'] 

"""


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
import seaborn as sns
import os
import glob
import sys
from datetime import datetime
import matplotlib as mpl
import warnings
warnings.filterwarnings('ignore')

# Set up matplotlib
mpl.use('SVG')
mpl.rcParams['svg.fonttype'] = 'none'
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_context("paper", font_scale=1.5)

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Set device
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Define model architectures - UPDATED for batch compatibility
class BatchCompatibleLSTMModel(nn.Module):
    """LSTM model with combined cation and batch encoding (from your third code)"""
    def __init__(self, input_size, combined_encoding_size, hidden_size1=64, hidden_size2=32, output_size=1, dropout_rate=0.3):
        super(BatchCompatibleLSTMModel, self).__init__()
        self.lstm1 = nn.LSTM(input_size, hidden_size1, batch_first=True)
        self.dropout1 = nn.Dropout(dropout_rate)
        
        self.lstm2 = nn.LSTM(hidden_size1, hidden_size2, batch_first=True)
        self.dropout2 = nn.Dropout(dropout_rate)
        
        # Combined LSTM output with cation+batch encoding
        self.fc1 = nn.Linear(hidden_size2 + combined_encoding_size, 16)
        self.relu = nn.ReLU()
        self.dropout3 = nn.Dropout(dropout_rate/2)
        self.fc2 = nn.Linear(16, output_size)
        
    def forward(self, x, combined_encoding):
        lstm1_out, _ = self.lstm1(x)
        lstm1_out = self.dropout1(lstm1_out)
        
        lstm2_out, _ = self.lstm2(lstm1_out)
        lstm2_out = self.dropout2(lstm2_out)
        
        lstm_out = lstm2_out[:, -1, :]
        combined = torch.cat((lstm_out, combined_encoding), dim=1)
        
        x = self.relu(self.fc1(combined))
        x = self.dropout3(x)
        x = self.fc2(x)
        
        return x

class CationOnlyLSTMModel(nn.Module):
    """Original LSTM model with only cation encoding"""
    def __init__(self, input_size, cation_size, hidden_size1=64, hidden_size2=32, output_size=1, dropout_rate=0.3):
        super(CationOnlyLSTMModel, self).__init__()
        self.lstm1 = nn.LSTM(input_size, hidden_size1, batch_first=True)
        self.dropout1 = nn.Dropout(dropout_rate)
        
        self.lstm2 = nn.LSTM(hidden_size1, hidden_size2, batch_first=True)
        self.dropout2 = nn.Dropout(dropout_rate)
        
        self.fc1 = nn.Linear(hidden_size2 + cation_size, 16)
        self.relu = nn.ReLU()
        self.dropout3 = nn.Dropout(dropout_rate/2)
        self.fc2 = nn.Linear(16, output_size)
        
    def forward(self, x, cation):
        lstm1_out, _ = self.lstm1(x)
        lstm1_out = self.dropout1(lstm1_out)
        
        lstm2_out, _ = self.lstm2(lstm1_out)
        lstm2_out = self.dropout2(lstm2_out)
        
        lstm_out = lstm2_out[:, -1, :]
        combined = torch.cat((lstm_out, cation), dim=1)
        
        x = self.relu(self.fc1(combined))
        x = self.dropout3(x)
        x = self.fc2(x)
        
        return x

class SingleCationLSTMModel(nn.Module):
    """Single-cation LSTM model without any encoding"""
    def __init__(self, input_size, hidden_size1=64, hidden_size2=32, output_size=1, dropout_rate=0.3):
        super(SingleCationLSTMModel, self).__init__()
        self.lstm1 = nn.LSTM(input_size, hidden_size1, batch_first=True)
        self.dropout1 = nn.Dropout(dropout_rate)
        
        self.lstm2 = nn.LSTM(hidden_size1, hidden_size2, batch_first=True)
        self.dropout2 = nn.Dropout(dropout_rate)
        
        self.fc1 = nn.Linear(hidden_size2, 16)
        self.relu = nn.ReLU()
        self.dropout3 = nn.Dropout(dropout_rate/2)
        self.fc2 = nn.Linear(16, output_size)
        
    def forward(self, x, encoding=None):  # encoding parameter kept for compatibility but ignored
        lstm1_out, _ = self.lstm1(x)
        lstm1_out = self.dropout1(lstm1_out)
        
        lstm2_out, _ = self.lstm2(lstm1_out)
        lstm2_out = self.dropout2(lstm2_out)
        
        lstm_out = lstm2_out[:, -1, :]
        
        x = self.relu(self.fc1(lstm_out))
        x = self.dropout3(x)
        x = self.fc2(x)
        
        return x

def detect_model_architecture(model_path):
    """
    Detect the model architecture based on the saved state dict
    Returns: (model_type, encoding_sizes)
    """
    try:
        state_dict = torch.load(model_path, map_location='cpu')
        
        if 'fc1.weight' in state_dict:
            fc1_input_size = state_dict['fc1.weight'].shape[1]
            lstm2_output_size = 32  # Default hidden_size2
            
            encoding_size = fc1_input_size - lstm2_output_size
            
            if encoding_size == 0:
                print("Detected SINGLE-CATION model (no encoding)")
                return "single_cation", {}
            elif encoding_size <= 4:  # Typical cation-only encoding size
                print(f"Detected CATION-ONLY model: encoding_size = {encoding_size}")
                return "cation_only", {"cation_size": encoding_size}
            else:  # Larger encoding size suggests cation + batch
                print(f"Detected BATCH-COMPATIBLE model: combined_encoding_size = {encoding_size}")
                return "batch_compatible", {"combined_encoding_size": encoding_size}
        else:
            print("WARNING: Could not detect model architecture. Defaulting to single-cation.")
            return "single_cation", {}
            
    except Exception as e:
        print(f"Error detecting model architecture: {e}")
        return "single_cation", {}

def get_batch_for_index(index, data_length):
    """
    Determine which batch an index belongs to based on the batch boundaries
    """
    # Define batch boundaries (same as in your training code)
    batch_boundaries = [0, 181, 363, 545, 727, data_length]
    batch_labels = ['batch_1', 'batch_2', 'batch_3', 'batch_4', 'batch_5']
    
    for i in range(len(batch_boundaries) - 1):
        if batch_boundaries[i] <= index < batch_boundaries[i + 1]:
            return batch_labels[i]
    
    # If index is beyond all boundaries, return the last batch
    return batch_labels[-1]

def get_encoding_for_batch(batch_name, cation_name, all_cations, all_batches):
    """
    Get the appropriate encoding for a specific batch and cation combination
    """
    if cation_name is None or all_cations is None:
        return np.array([1.0])  # Single cation case
    
    # Create cation encoding
    cation_encoder = OneHotEncoder(sparse_output=False)
    cation_encoder.fit(np.array(all_cations).reshape(-1, 1))
    cation_encoding = cation_encoder.transform(np.array([cation_name]).reshape(-1, 1))[0]
    
    if batch_name is None or all_batches is None:
        return cation_encoding  # Cation-only case
    
    # Create batch encoding
    batch_encoder = OneHotEncoder(sparse_output=False)
    batch_encoder.fit(np.array(all_batches).reshape(-1, 1))
    batch_encoding = batch_encoder.transform(np.array([batch_name]).reshape(-1, 1))[0]
    
    # Combine encodings
    combined_encoding = np.concatenate([cation_encoding, batch_encoding])
    return combined_encoding

def get_instance_perturbation_importance_flexible(model, x_instance, encoding_instance, 
                                                feature_names, time_steps, device,
                                                model_type, n_perturbations=50, noise_factor=0.1):
    """
    Flexible perturbation importance that works with all model architectures
    """
    model.eval()
    
    # Ensure inputs are properly shaped
    if len(x_instance.shape) == 2:
        x_instance = x_instance.reshape(1, x_instance.shape[0], x_instance.shape[1])
    if len(encoding_instance.shape) == 1:
        encoding_instance = encoding_instance.reshape(1, -1)
    
    # Get baseline prediction
    x_tensor = torch.FloatTensor(x_instance).to(device)
    encoding_tensor = torch.FloatTensor(encoding_instance).to(device)
    
    with torch.no_grad():
        if model_type == "single_cation":
            baseline_pred = model(x_tensor).cpu().numpy()[0, 0]
        else:
            baseline_pred = model(x_tensor, encoding_tensor).cpu().numpy()[0, 0]
    
    print(f"Baseline prediction: {baseline_pred:.6f}")
    
    # Initialize importance arrays
    feature_importance = np.zeros(len(feature_names))
    temporal_importance = np.zeros((time_steps, len(feature_names)))
    feature_confidence = np.zeros(len(feature_names))
    
    # For each feature
    for feature_idx in range(len(feature_names)):
        if (feature_idx + 1) % 10 == 0:
            print(f"Processing feature {feature_idx + 1}/{len(feature_names)}: {feature_names[feature_idx]}")
        
        feature_perturbations = []
        
        # Calculate feature statistics for perturbation
        feature_values = x_instance[0, :, feature_idx]
        feature_std = np.std(feature_values)
        feature_mean = np.mean(feature_values)
        
        # Determine perturbation magnitude
        if feature_std > 1e-8:
            perturbation_magnitude = feature_std * noise_factor
        else:
            perturbation_magnitude = max(abs(feature_mean) * 0.01, 1e-6)
        
        # For each time step
        for t in range(time_steps):
            time_perturbations = []
            
            # Multiple perturbations
            for _ in range(n_perturbations):
                x_perturbed = x_instance.copy()
                
                # Add noise
                noise = np.random.normal(0, perturbation_magnitude)
                x_perturbed[0, t, feature_idx] += noise
                
                # Get perturbed prediction
                x_pert_tensor = torch.FloatTensor(x_perturbed).to(device)
                with torch.no_grad():
                    try:
                        if model_type == "single_cation":
                            pert_pred = model(x_pert_tensor).cpu().numpy()[0, 0]
                        else:
                            pert_pred = model(x_pert_tensor, encoding_tensor).cpu().numpy()[0, 0]
                        
                        importance = abs(baseline_pred - pert_pred)
                        time_perturbations.append(importance)
                    except Exception as e:
                        print(f"Error in perturbation for feature {feature_idx}, time {t}: {e}")
                        time_perturbations.append(0.0)
            
            # Store temporal importance
            if time_perturbations:
                temporal_importance[t, feature_idx] = np.mean(time_perturbations)
                feature_perturbations.extend(time_perturbations)
        
        # Overall feature importance (sum across time steps)
        feature_importance[feature_idx] = np.sum(temporal_importance[:, feature_idx])
        
        # Confidence (standard deviation across all perturbations)
        if feature_perturbations:
            feature_confidence[feature_idx] = np.std(feature_perturbations)
        else:
            feature_confidence[feature_idx] = 0.0
    
    return feature_importance, temporal_importance, feature_confidence

def analyze_specific_timepoint_with_correct_batch(model, scaler_X, scaler_y, csv_data, target_column, 
                                                feature_columns, time_point, model_type, time_steps, 
                                                correct_batch, cation_name, all_cations, all_batches,
                                                device=device, n_perturbations=50, noise_factor=0.1,
                                                time_conversion_factor=1.1):
    """
    Analyze specific timepoint using the CORRECT batch encoding for that time point
    """
    
    # Check if we have enough history
    if time_point < time_steps:
        print(f"Error: time_point {time_point} < time_steps {time_steps}")
        return None
    
    # Convert index to real time
    real_time = time_point * time_conversion_factor
    
    # Get the sequence that leads to this prediction
    start_idx = time_point - time_steps
    end_idx = time_point
    
    # Extract the sequence data
    sequence_data = csv_data[feature_columns].iloc[start_idx:end_idx].values
    actual_target = csv_data[target_column].iloc[time_point]
    
    # Scale the data (same as during training)
    sequence_scaled = scaler_X.transform(sequence_data)
    sequence_scaled = sequence_scaled.reshape(1, time_steps, -1)  # Add batch dimension
    
    # Get the CORRECT encoding for this specific time point
    encoding_instance = get_encoding_for_batch(correct_batch, cation_name, all_cations, all_batches)
    
    # Get the model's prediction for this specific sequence
    model.eval()
    with torch.no_grad():
        x_tensor = torch.FloatTensor(sequence_scaled).to(device)
        
        if model_type == "single_cation":
            prediction_scaled = model(x_tensor).cpu().numpy()[0, 0]
        else:
            encoding_tensor = torch.FloatTensor(encoding_instance.reshape(1, -1)).to(device)
            prediction_scaled = model(x_tensor, encoding_tensor).cpu().numpy()[0, 0]
        
        prediction_original = scaler_y.inverse_transform([[prediction_scaled]])[0, 0]
    
    error = abs(actual_target - prediction_original)
    
    print(f"\nTime point {time_point} (real time: {real_time:.1f}s, batch: {correct_batch}):")
    print(f"  Actual value: {actual_target:.6f}")
    print(f"  Predicted value: {prediction_original:.6f}")
    print(f"  Error: {error:.6f}")
    print(f"  Relative error: {100*error/abs(actual_target):.2f}%" if actual_target != 0 else "  Relative error: inf%")
    
    # Now run perturbation analysis on this specific sequence
    feature_importance, temporal_importance, confidence = get_instance_perturbation_importance_flexible(
        model, sequence_scaled, encoding_instance.reshape(1, -1),
        feature_columns, time_steps, device, model_type, n_perturbations, noise_factor
    )
    
    return {
        'time_point': time_point,
        'real_time': real_time,
        'batch_used': correct_batch,  # NEW: track which batch was used
        'actual': actual_target,
        'predicted': prediction_original,
        'error': error,
        'feature_importance': feature_importance,
        'temporal_importance': temporal_importance,
        'confidence': confidence,
        'sequence_data': sequence_scaled,
        'sequence_original': sequence_data,
        'model_type': model_type
    }

def get_user_analysis_choice():
    """
    Interactive function to get user's choice for analysis type
    Returns: (analysis_type, manual_time_points)
    """
    print("\n" + "="*60)
    print("TIME POINT ANALYSIS SELECTION")
    print("="*60)
    print("\nChoose your analysis approach:")
    print("1. AUTOMATIC - Find and analyze error spikes automatically")
    print("   (Finds high-error time points using percentile threshold)")
    print("2. MANUAL - Specify exact time points to analyze")
    print("   (You provide specific indices or time values)")
    
    while True:
        choice = input("\nEnter your choice (1 or 2): ").strip()
        
        if choice == '1':
            print("\n✅ Selected: AUTOMATIC error spike detection")
            return "automatic", None
        elif choice == '2':
            print("\n✅ Selected: MANUAL time point specification")
            
            # Get manual time points
            manual_points = get_manual_time_points()
            return "manual", manual_points
        else:
            print("❌ Invalid choice. Please enter 1 or 2.")

def get_manual_time_points():
    """
    Get manual time points from user input
    Returns: list of time points (indices)
    """
    print("\n" + "-"*40)
    print("MANUAL TIME POINT INPUT")
    print("-"*40)
    print("You can specify time points in two ways:")
    print("1. As indices (e.g., 100, 250, 400)")
    print("2. As real time values with 't' suffix (e.g., 110t, 275t, 440t)")
    print("   (Real time will be converted to indices using your conversion factor)")
    print("\nExamples:")
    print("  Indices: 100,250,400,600")
    print("  Real time: 110t,275t,440t,660t")
    print("  Mixed: 100,275t,400,660t")
    
    while True:
        user_input = input("\nEnter time points (comma-separated): ").strip()
        
        if not user_input:
            print("❌ Please enter at least one time point.")
            continue
        
        try:
            time_points = []
            parts = [p.strip() for p in user_input.split(',')]
            
            for part in parts:
                if part.endswith('t'):
                    # Real time value - convert to index
                    real_time = float(part[:-1])
                    index = int(real_time / TIME_CONVERSION_FACTOR)
                    time_points.append(index)
                    print(f"  Real time {real_time}s → Index {index}")
                else:
                    # Direct index
                    index = int(part)
                    real_time = index * TIME_CONVERSION_FACTOR
                    time_points.append(index)
                    print(f"  Index {index} → Real time {real_time:.1f}s")
            
            if not time_points:
                print("❌ No valid time points found.")
                continue
            
            # Sort and remove duplicates
            time_points = sorted(list(set(time_points)))
            
            print(f"\n✅ Will analyze {len(time_points)} time points:")
            for tp in time_points:
                rt = tp * TIME_CONVERSION_FACTOR
                print(f"   Index {tp} (Real time: {rt:.1f}s)")
            
            # Confirm with user
            confirm = input("\nProceed with these time points? (y/n): ").strip().lower()
            if confirm in ['y', 'yes']:
                return time_points
            else:
                print("Let's try again...")
                
        except ValueError as e:
            print(f"❌ Error parsing input: {e}")
            print("Please use the format: 100,250,400 or 110t,275t,440t")

def analyze_manual_timepoints_flexible(csv_path, model_path, target_column, manual_time_points,
                                     cation_name=None, all_cations=None,
                                     batch_name=None, all_batches=None,
                                     time_steps=5, output_dir=None, time_conversion_factor=1.1):
    """
    Analyze manually specified time points with correct batch encoding
    """
    
    print(f"Analyzing manually specified time points for: {csv_path}")
    print(f"Target column: {target_column}")
    print(f"Time points to analyze: {manual_time_points}")
    print(f"Time conversion factor: {time_conversion_factor}x")
    
    # Load the data
    data = pd.read_csv(csv_path)
    print(f"Loaded data shape: {data.shape}")
    
    # Get feature columns (assuming they start with 'Mean')
    feature_columns = [col for col in data.columns if col.startswith('Mean') and col != target_column]
    print(f"Found {len(feature_columns)} feature columns")
    
    # Prepare the data (same as training)
    X = data[feature_columns].values
    y = data[target_column].values
    
    # Scale the data
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    
    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
    
    # Detect model architecture first
    input_size = len(feature_columns)
    model_type, params = detect_model_architecture(model_path)
    
    print(f"Model architecture detected: {model_type.upper()}")
    if model_type == "batch_compatible":
        print(f"Using cation: {cation_name}")
        print("Will automatically use correct batch encoding for each time segment")
    elif model_type == "cation_only":
        print(f"Using cation: {cation_name}")
    else:
        print("Single-cation model - no encoding needed")
    
    # Load the model
    if model_type == "batch_compatible":
        model = BatchCompatibleLSTMModel(input_size, params["combined_encoding_size"], dropout_rate=0.2).to(device)
    elif model_type == "cation_only":
        model = CationOnlyLSTMModel(input_size, params["cation_size"], dropout_rate=0.2).to(device)
    else:
        model = SingleCationLSTMModel(input_size, dropout_rate=0.2).to(device)
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    
    # Filter out time points that don't have enough history
    valid_time_points = [tp for tp in manual_time_points if tp >= time_steps]
    invalid_time_points = [tp for tp in manual_time_points if tp < time_steps]
    
    if invalid_time_points:
        print(f"\n⚠️  Warning: Excluding {len(invalid_time_points)} time points with insufficient history:")
        for tp in invalid_time_points:
            print(f"   Index {tp} (Real time: {tp * time_conversion_factor:.1f}s) - needs >= {time_steps} history")
    
    if not valid_time_points:
        print("\n❌ No valid time points to analyze!")
        return None
    
    print(f"\n✅ Will analyze {len(valid_time_points)} valid time points")
    
    # Analyze each manually specified time point
    results = {}
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    if output_dir is None:
        output_dir = f"manual_time_analysis_{model_type}_{timestamp}"
    
    # Create the output directory
    os.makedirs(output_dir, exist_ok=True)
    print(f"Saving results to: {output_dir}")
    
    for i, time_point in enumerate(valid_time_points):
        real_time = time_point * time_conversion_factor
        
        # Determine which batch this time point belongs to
        correct_batch = get_batch_for_index(time_point, len(data))
        
        print(f"\n[{i+1}/{len(valid_time_points)}] Analyzing time point {time_point} (real time: {real_time:.1f}s, batch: {correct_batch})")
        
        try:
            result = analyze_specific_timepoint_with_correct_batch(
                model, scaler_X, scaler_y, data, target_column, 
                feature_columns, time_point, model_type, time_steps, correct_batch,
                cation_name, all_cations, all_batches,
                time_conversion_factor=time_conversion_factor
            )
            
            if result is not None:
                results[f"timepoint_{time_point}"] = result
                
                # Create visualization for this time point
                create_timepoint_visualization_flexible(result, feature_columns, time_steps, 
                                                      f"timepoint_{time_point}", output_dir, time_conversion_factor)
                
        except Exception as e:
            print(f"  ✗ Error analyzing time point {time_point}: {e}")
            continue
    
    # Create summary visualization if we have results
    if results:
        create_summary_visualization_manual(results, feature_columns, output_dir, time_conversion_factor)
        save_timepoint_summary_flexible(results, feature_columns, output_dir, time_conversion_factor)
    
    return results

def analyze_single_experiment_timepoints_flexible(csv_path, model_path, target_column, 
                                                cation_name=None, all_cations=None,
                                                batch_name=None, all_batches=None,
                                                error_threshold_percentile=95, max_analyses=10, 
                                                time_steps=5, output_dir=None, time_conversion_factor=1.1):
    """
    Flexible analysis that works with batch-compatible, cation-only, and single-cation models
    Now uses CORRECT batch encoding for each time segment automatically!
    
    Args:
        csv_path: Path to your CSV file
        model_path: Path to your trained model
        target_column: Column name you're predicting
        cation_name: Name of the cation (required for multi-cation models)
        all_cations: List of all possible cations (required for multi-cation models)
        batch_name: IGNORED - will use appropriate batch for each time point
        all_batches: List of all possible batches (required for batch-compatible models)
        error_threshold_percentile: Percentile threshold for error spikes (default 95%)
        max_analyses: Maximum number of time points to analyze
        time_steps: Number of historical time steps the model uses
        time_conversion_factor: Factor to convert index to real time (default 1.1)
    """
    
    print(f"Analyzing time-specific errors for: {csv_path}")
    print(f"Target column: {target_column}")
    print(f"Time conversion factor: {time_conversion_factor}x")
    
    # Load the data
    data = pd.read_csv(csv_path)
    print(f"Loaded data shape: {data.shape}")
    
    # Get feature columns (assuming they start with 'Mean')
    feature_columns = [col for col in data.columns if col.startswith('Mean') and col != target_column]
    print(f"Found {len(feature_columns)} feature columns")
    
    # Prepare the data (same as training)
    X = data[feature_columns].values
    y = data[target_column].values
    
    # Scale the data
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    
    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
    
    # Detect model architecture first
    input_size = len(feature_columns)
    model_type, params = detect_model_architecture(model_path)
    
    print(f"Model architecture detected: {model_type.upper()}")
    if model_type == "batch_compatible":
        print(f"Using cation: {cation_name}")
        print("Will automatically use correct batch encoding for each time segment")
    elif model_type == "cation_only":
        print(f"Using cation: {cation_name}")
    else:
        print("Single-cation model - no encoding needed")
    
    # Load the model (we'll create encodings dynamically)
    if model_type == "batch_compatible":
        model = BatchCompatibleLSTMModel(input_size, params["combined_encoding_size"], dropout_rate=0.2).to(device)
    elif model_type == "cation_only":
        model = CationOnlyLSTMModel(input_size, params["cation_size"], dropout_rate=0.2).to(device)
    else:
        model = SingleCationLSTMModel(input_size, dropout_rate=0.2).to(device)
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    
    # Generate predictions for the entire dataset with CORRECT batch encodings
    predictions = []
    batch_assignments = []  # Track which batch was used for each prediction
    
    print("\nGenerating predictions with correct batch encodings...")
    
    with torch.no_grad():
        for i in range(time_steps, len(X_scaled)):
            # Create sequence
            sequence = X_scaled[i-time_steps:i].reshape(1, time_steps, -1)
            x_tensor = torch.FloatTensor(sequence).to(device)
            
            # Determine which batch this index belongs to
            current_batch = get_batch_for_index(i, len(X_scaled))
            batch_assignments.append(current_batch)
            
            # Get the appropriate encoding for this time point
            if model_type == "single_cation":
                pred_scaled = model(x_tensor).cpu().numpy()[0, 0]
            else:
                # Get correct encoding for this specific time point
                encoding_instance = get_encoding_for_batch(current_batch, cation_name, all_cations, all_batches)
                encoding_tensor = torch.FloatTensor(encoding_instance.reshape(1, -1)).to(device)
                pred_scaled = model(x_tensor, encoding_tensor).cpu().numpy()[0, 0]
            
            pred_original = scaler_y.inverse_transform([[pred_scaled]])[0, 0]
            predictions.append(pred_original)
            
            # Print progress for batch transitions
            if i == time_steps or (i > time_steps and batch_assignments[-1] != batch_assignments[-2]):
                real_time = i * time_conversion_factor
                print(f"  Index {i} (time {real_time:.1f}s): Using {current_batch} encoding")
    
    predictions = np.array(predictions)
    
    # Print batch usage summary
    batch_usage = pd.Series(batch_assignments).value_counts().sort_index()
    print(f"\nBatch encoding usage summary:")
    for batch, count in batch_usage.items():
        print(f"  {batch}: {count} predictions")
    
    # Adjust actual values to match predictions (remove first time_steps values)
    actual_values = y[time_steps:]
    
    print(f"Generated {len(predictions)} predictions")
    print(f"Average error: {np.mean(np.abs(actual_values - predictions)):.6f}")
    
    # Create a subset of the data for analysis (only the part with predictions)
    analysis_data = data.iloc[time_steps:].copy()
    analysis_data = analysis_data.reset_index(drop=True)
    
    # Add batch information to analysis data for time-specific analysis
    analysis_batch_assignments = batch_assignments.copy()
    
    # Find and analyze error spikes
    results = find_and_analyze_error_spikes_flexible(
        model, scaler_X, scaler_y, analysis_data, target_column, 
        feature_columns, predictions, model_type, analysis_batch_assignments,
        cation_name, all_cations, all_batches,
        error_threshold_percentile, max_analyses, time_steps, output_dir, time_conversion_factor
    )
    
    return results

def find_and_analyze_error_spikes_flexible(model, scaler_X, scaler_y, csv_data, target_column, 
                                         feature_columns, predictions, model_type, batch_assignments,
                                         cation_name, all_cations, all_batches,
                                         error_threshold_percentile=95, max_analyses=10, 
                                         time_steps=5, output_dir=None, time_conversion_factor=1.1):
    """
    Flexible error spike analysis that works with all model architectures
    Now uses correct batch encoding for each specific analysis!
    """
    
    # Calculate errors
    actual_values = csv_data[target_column].values
    errors = np.abs(actual_values - predictions)
    
    # Find high-error time points
    error_threshold = np.percentile(errors, error_threshold_percentile)
    high_error_indices = np.where(errors > error_threshold)[0]
    
    # Filter out indices that don't have enough history
    high_error_indices = [idx for idx in high_error_indices if idx >= time_steps]
    
    # Sort by error magnitude and take the worst ones
    error_magnitudes = [(idx, errors[idx]) for idx in high_error_indices]
    error_magnitudes.sort(key=lambda x: x[1], reverse=True)
    
    # Limit the number of analyses
    analyses_to_perform = min(max_analyses, len(error_magnitudes))
    
    print(f"\nFound {len(high_error_indices)} time points with errors > {error_threshold:.6f}")
    print(f"Will analyze the worst {analyses_to_perform} cases")
    print(f"Model architecture: {model_type.upper()}")
    
    # Convert indices to real times for display and show batch distribution
    if high_error_indices:
        real_times = [idx * time_conversion_factor for idx in high_error_indices[:5]]  # Show first 5
        error_batches = [batch_assignments[idx] if idx < len(batch_assignments) else 'unknown' 
                        for idx in high_error_indices[:5]]
        print(f"Sample error spike times: {[f'{t:.1f}s ({b})' for t, b in zip(real_times, error_batches)]}")
    
    # Analyze each high-error time point
    results = {}
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    if output_dir is None:
        output_dir = f"time_specific_analysis_{model_type}_{timestamp}"
    
    # Create the output directory
    os.makedirs(output_dir, exist_ok=True)
    print(f"Saving results to: {output_dir}")
    
    for i in range(analyses_to_perform):
        idx, error_magnitude = error_magnitudes[i]
        real_time = idx * time_conversion_factor
        
        # Determine which batch this error spike belongs to
        spike_batch = batch_assignments[idx] if idx < len(batch_assignments) else get_batch_for_index(idx + time_steps, len(csv_data))
        
        print(f"\n[{i+1}/{analyses_to_perform}] Analyzing time point {idx} (real time: {real_time:.1f}s, error: {error_magnitude:.6f}, batch: {spike_batch})")
        
        try:
            result = analyze_specific_timepoint_with_correct_batch(
                model, scaler_X, scaler_y, csv_data, target_column, 
                feature_columns, idx, model_type, time_steps, spike_batch,
                cation_name, all_cations, all_batches,
                time_conversion_factor=time_conversion_factor
            )
            
            if result is not None:
                results[f"timepoint_{idx}"] = result
                
                # Create visualization for this time point
                create_timepoint_visualization_flexible(result, feature_columns, time_steps, 
                                                      f"timepoint_{idx}", output_dir, time_conversion_factor)
                
        except Exception as e:
            print(f"  ✗ Error analyzing time point {idx}: {e}")
            continue
    
    # Create summary visualization
    if results:
        create_summary_visualization(results, feature_columns, output_dir, time_conversion_factor)
        save_timepoint_summary_flexible(results, feature_columns, output_dir, time_conversion_factor)
    
    return results

# Copy the visualization functions from the original code
def create_timepoint_visualization_flexible(result, feature_columns, time_steps, name, output_dir, time_conversion_factor=1.1):
    """Create visualization for a specific time point analysis - works with all model architectures"""
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    feature_imp = result['feature_importance']
    temporal_imp = result['temporal_importance']
    confidence = result['confidence']
    model_type = result.get('model_type', 'unknown')
    batch_used = result.get('batch_used', 'unknown')
    
    # 1. Feature importance with confidence
    top_n = min(15, len(feature_columns))
    sorted_idx = np.argsort(feature_imp)[-top_n:]
    y_pos = np.arange(len(sorted_idx))
    
    ax1.barh(y_pos, feature_imp[sorted_idx], xerr=confidence[sorted_idx], 
            capsize=3, color='red', alpha=0.7)
    ax1.set_yticks(y_pos)
    
    # Truncate long feature names
    truncated_names = [name[:30] + '...' if len(name) > 30 else name 
                     for name in [feature_columns[i] for i in sorted_idx]]
    ax1.set_yticklabels(truncated_names, fontsize=8)
    ax1.set_xlabel('Feature Importance')
    ax1.set_title(f'Top {top_n} Important Features - {model_type.upper()} ({batch_used})')
    ax1.grid(axis='x', alpha=0.3)
    
    # 2. Temporal heatmap
    if len(sorted_idx) > 0:
        im = ax2.imshow(temporal_imp[:, sorted_idx].T, aspect='auto', cmap='Reds')
        ax2.set_xticks(range(time_steps))
        ax2.set_xticklabels([f't-{time_steps-i}' for i in range(time_steps)])
        ax2.set_yticks(range(len(sorted_idx)))
        ax2.set_yticklabels(truncated_names, fontsize=8)
        ax2.set_title('Temporal Feature Importance')
        ax2.set_xlabel('Time Step')
        plt.colorbar(im, ax=ax2, label='Importance')
    
    # 3. Input sequence for top features (original values)
    top_3_idx = sorted_idx[-min(3, len(sorted_idx)):]
    sequence_original = result['sequence_original']
    
    for j, idx in enumerate(top_3_idx):
        label = feature_columns[idx][:20] + '...' if len(feature_columns[idx]) > 20 else feature_columns[idx]
        ax3.plot(sequence_original[:, idx], label=label, 
                linewidth=2, marker='o', markersize=4)
    
    ax3.set_title('Input Sequence (Top Features) - Original Values')
    ax3.set_xlabel('Time Step (Historical)')
    ax3.set_ylabel('Original Intensity')
    ax3.legend(fontsize=8)
    ax3.grid(alpha=0.3)
    
    # 4. Summary information
    ax4.axis('off')
    rel_error = 100*result['error']/abs(result['actual']) if result['actual'] != 0 else float('inf')
    
    summary_text = f"""
Time-Specific Analysis: {name}
Model Architecture: {model_type.upper()}
Batch Used: {batch_used}
Time Point: {result['time_point']} (Real Time: {result['real_time']:.1f}s)

Actual Value: {result['actual']:.6f}
Predicted Value: {result['predicted']:.6f}
Absolute Error: {result['error']:.6f}
Relative Error: {rel_error:.2f}%

Most Important Feature:
{feature_columns[np.argmax(feature_imp)][:40]}...
(Importance: {np.max(feature_imp):.8f})

Most Critical Time Step:
t-{time_steps - np.unravel_index(np.argmax(temporal_imp), temporal_imp.shape)[0]}
(Feature: {feature_columns[np.unravel_index(np.argmax(temporal_imp), temporal_imp.shape)[1]][:30]}...)

Historical Data Range:
t-{time_steps} to t-1 (leading to prediction at {result['real_time']:.1f}s)
    """
    ax4.text(0.05, 0.95, summary_text, transform=ax4.transAxes, 
            fontsize=10, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightcoral", alpha=0.3))
    
    plt.suptitle(f'Time-Specific Feature Analysis: {name} ({result["real_time"]:.1f}s, {batch_used}) - {model_type.upper()}', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{name}_analysis.png'), 
               dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, f'{name}_analysis.svg'), 
           bbox_inches='tight', format='svg')
    plt.close()

def save_timepoint_summary_flexible(results, feature_columns, output_dir, time_conversion_factor=1.1):
    """Save detailed summary of time-specific analysis - works with all model architectures"""
    
    model_types = [result.get('model_type', 'unknown') for result in results.values()]
    model_type = model_types[0] if model_types else 'unknown'
    
    with open(os.path.join(output_dir, 'timepoint_analysis_summary.txt'), 'w') as f:
        f.write("Time-Specific Feature Importance Analysis Summary\n")
        f.write("="*60 + "\n\n")
        f.write(f"Model Architecture: {model_type.upper()}\n")
        f.write(f"Analyzed {len(results)} time points with high prediction errors\n")
        f.write(f"Time conversion factor: {time_conversion_factor}x (index → real time)\n")
        f.write(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # Summary statistics
        errors = [result['error'] for result in results.values()]
        time_points = [result['time_point'] for result in results.values()]
        real_times = [result['real_time'] for result in results.values()]
        batches_used = [result.get('batch_used', 'unknown') for result in results.values()]
        
        f.write("ERROR STATISTICS:\n")
        f.write(f"  Average error: {np.mean(errors):.6f}\n")
        f.write(f"  Maximum error: {np.max(errors):.6f} (at index {time_points[np.argmax(errors)]}, real time {real_times[np.argmax(errors)]:.1f}s)\n")
        f.write(f"  Minimum error: {np.min(errors):.6f} (at index {time_points[np.argmin(errors)]}, real time {real_times[np.argmin(errors)]:.1f}s)\n")
        f.write(f"  Error std dev: {np.std(errors):.6f}\n\n")
        
        # Batch usage statistics
        batch_counts = pd.Series(batches_used).value_counts()
        f.write("BATCH USAGE IN ERROR SPIKES:\n")
        for batch, count in batch_counts.items():
            f.write(f"  {batch}: {count} error spikes\n")
        f.write("\n")
        
        # Individual time point details
        f.write("INDIVIDUAL TIME POINT ANALYSIS:\n")
        f.write("-" * 40 + "\n")
        
        for name, result in results.items():
            f.write(f"\n{name.upper()}:\n")
            f.write(f"  Model Architecture: {result.get('model_type', 'unknown').upper()}\n")
            f.write(f"  Batch Used: {result.get('batch_used', 'unknown')}\n")
            f.write(f"  Time Point (Index): {result['time_point']}\n")
            f.write(f"  Real Time: {result['real_time']:.1f}s\n")
            f.write(f"  Actual: {result['actual']:.8f}\n")
            f.write(f"  Predicted: {result['predicted']:.8f}\n")
            f.write(f"  Error: {result['error']:.8f}\n")
            
            rel_error = 100*result['error']/abs(result['actual']) if result['actual'] != 0 else float('inf')
            f.write(f"  Relative Error: {rel_error:.2f}%\n\n")
            
            f.write("  Top 5 Contributing Features:\n")
            top_idx = np.argsort(result['feature_importance'])[-5:][::-1]
            for i, idx in enumerate(top_idx):
                f.write(f"    {i+1}. {feature_columns[idx]}: {result['feature_importance'][idx]:.10f} "
                       f"(±{result['confidence'][idx]:.10f})\n")
            
            # Most critical time step
            max_temporal_idx = np.unravel_index(np.argmax(result['temporal_importance']), 
                                              result['temporal_importance'].shape)
            f.write(f"  Most Critical Historical Step: t-{5 - max_temporal_idx[0]} "
                   f"(feature: {feature_columns[max_temporal_idx[1]]})\n")
            f.write("\n" + "-"*40 + "\n")
        
        # Overall feature ranking
        f.write("\nOVERALL FEATURE RANKING (across all error spikes):\n")
        n_features = len(feature_columns)
        aggregated_importance = np.zeros(n_features)
        
        for result in results.values():
            aggregated_importance += result['feature_importance']
        
        aggregated_importance /= len(results)
        sorted_overall_idx = np.argsort(aggregated_importance)[::-1]
        
        for i, idx in enumerate(sorted_overall_idx):  
            f.write(f"  {i+1:2d}. {feature_columns[idx]}: {aggregated_importance[idx]:.8f}\n")
        
        f.write(f"\nMODEL ARCHITECTURE INFO:\n")
        f.write(f"  Detected architecture: {model_type.upper()}\n")
        if model_type == "batch_compatible":
            f.write(f"  Uses cation + batch encoding: YES (automatic batch selection)\n")
        elif model_type == "cation_only":
            f.write(f"  Uses cation encoding only: YES\n")
        else:
            f.write(f"  Uses encoding: NO (single-cation model)\n")
        
        f.write(f"\nTIME CONVERSION INFO:\n")
        f.write(f"  All times shown as: index × {time_conversion_factor} = real_time_seconds\n")
        f.write(f"  Example: index 100 = {100 * time_conversion_factor:.1f}s real time\n")

def create_summary_visualization(results, feature_columns, output_dir, time_conversion_factor=1.1):
    """Create summary visualization across all analyzed time points"""
    
    # Aggregate feature importance across all time points
    n_features = len(feature_columns)
    aggregated_importance = np.zeros(n_features)
    aggregated_confidence = np.zeros(n_features)
    
    for result in results.values():
        aggregated_importance += result['feature_importance']
        aggregated_confidence += result['confidence']
    
    # Average the importance scores
    aggregated_importance /= len(results)
    aggregated_confidence /= len(results)
    
    # Get model type for title
    model_type = next(iter(results.values())).get('model_type', 'unknown')
    
    # Create visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    
    # 1. Top features causing errors across all time points
    top_n = min(20, len(feature_columns))
    sorted_idx = np.argsort(aggregated_importance)[-top_n:]
    y_pos = np.arange(len(sorted_idx))
    
    ax1.barh(y_pos, aggregated_importance[sorted_idx], 
            xerr=aggregated_confidence[sorted_idx], 
            capsize=3, color='darkred', alpha=0.7)
    ax1.set_yticks(y_pos)
    
    truncated_names = [name[:40] + '...' if len(name) > 40 else name 
                     for name in [feature_columns[i] for i in sorted_idx]]
    ax1.set_yticklabels(truncated_names, fontsize=9)
    ax1.set_xlabel('Average Feature Importance')
    ax1.set_title(f'Top {top_n} Features Causing Prediction Errors ({model_type.upper()})')
    ax1.grid(axis='x', alpha=0.3)
    
    # 2. Error distribution across analyzed time points with batch info
    time_points = [result['time_point'] for result in results.values()]
    real_times = [result['real_time'] for result in results.values()]
    errors = [result['error'] for result in results.values()]
    batches = [result.get('batch_used', 'unknown') for result in results.values()]
    
    # Color points by batch
    batch_colors = {'batch_1': 'blue', 'batch_2': 'orange', 'batch_3': 'green', 
                    'batch_4': 'red', 'batch_5': 'purple', 'unknown': 'gray'}
    
    for batch in set(batches):
        mask = [b == batch for b in batches]
        if any(mask):
            batch_times = [t for t, m in zip(real_times, mask) if m]
            batch_errors = [e for e, m in zip(errors, mask) if m]
            ax2.scatter(batch_times, batch_errors, c=batch_colors.get(batch, 'gray'), 
                       alpha=0.7, s=100, label=f'{batch} ({sum(mask)})')
    
    ax2.set_xlabel('Real Time (seconds)')
    ax2.set_ylabel('Prediction Error')
    ax2.set_title(f'Error Spikes by Batch ({model_type.upper()})')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # Add text annotations for the worst cases
    worst_indices = np.argsort(errors)[-3:]  # Top 3 worst
    for idx in worst_indices:
        ax2.annotate(f'{real_times[idx]:.1f}s\n{batches[idx]}\nerr={errors[idx]:.4f}', 
                    (real_times[idx], errors[idx]),
                    xytext=(10, 10), textcoords='offset points',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                    fontsize=8)
    
    plt.suptitle(f'Error Spike Summary - {model_type.upper()} Model (Correct Batch Encoding)', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'error_spike_summary_{model_type}_batched.png'), 
               dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, f'error_spike_summary_{model_type}_batched.svg'), 
           bbox_inches='tight', format='svg')
    plt.close()

def create_summary_visualization_manual(results, feature_columns, output_dir, time_conversion_factor=1.1):
    """Create summary visualization for manually selected time points"""
    
    # Aggregate feature importance across all time points
    n_features = len(feature_columns)
    aggregated_importance = np.zeros(n_features)
    aggregated_confidence = np.zeros(n_features)
    
    for result in results.values():
        aggregated_importance += result['feature_importance']
        aggregated_confidence += result['confidence']
    
    # Average the importance scores
    aggregated_importance /= len(results)
    aggregated_confidence /= len(results)
    
    # Get model type for title
    model_type = next(iter(results.values())).get('model_type', 'unknown')
    
    # Create visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    
    # 1. Top features across all manually selected time points
    top_n = min(20, len(feature_columns))
    sorted_idx = np.argsort(aggregated_importance)[-top_n:]
    y_pos = np.arange(len(sorted_idx))
    
    ax1.barh(y_pos, aggregated_importance[sorted_idx], 
            xerr=aggregated_confidence[sorted_idx], 
            capsize=3, color='darkblue', alpha=0.7)
    ax1.set_yticks(y_pos)
    
    truncated_names = [name[:40] + '...' if len(name) > 40 else name 
                     for name in [feature_columns[i] for i in sorted_idx]]
    ax1.set_yticklabels(truncated_names, fontsize=9)
    ax1.set_xlabel('Average Feature Importance')
    ax1.set_title(f'Top {top_n} Important Features (Manual Selection - {model_type.upper()})')
    ax1.grid(axis='x', alpha=0.3)
    
    # 2. Distribution of manually selected time points with batch info
    time_points = [result['time_point'] for result in results.values()]
    real_times = [result['real_time'] for result in results.values()]
    errors = [result['error'] for result in results.values()]
    batches = [result.get('batch_used', 'unknown') for result in results.values()]
    
    # Color points by batch
    batch_colors = {'batch_1': 'blue', 'batch_2': 'orange', 'batch_3': 'green', 
                    'batch_4': 'red', 'batch_5': 'purple', 'unknown': 'gray'}
    
    for batch in set(batches):
        mask = [b == batch for b in batches]
        if any(mask):
            batch_times = [t for t, m in zip(real_times, mask) if m]
            batch_errors = [e for e, m in zip(errors, mask) if m]
            ax2.scatter(batch_times, batch_errors, c=batch_colors.get(batch, 'gray'), 
                       alpha=0.7, s=100, label=f'{batch} ({sum(mask)})')
    
    ax2.set_xlabel('Real Time (seconds)')
    ax2.set_ylabel('Prediction Error')
    ax2.set_title(f'Manual Time Point Analysis ({model_type.upper()})')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # Add annotations for all points since they were manually selected
    for i, (rt, err, batch) in enumerate(zip(real_times, errors, batches)):
        ax2.annotate(f'{rt:.1f}s\n{batch}\nerr={err:.4f}', 
                    (rt, err),
                    xytext=(5, 5), textcoords='offset points',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='lightyellow', alpha=0.7),
                    fontsize=7)
    
    plt.suptitle(f'Manual Time Point Analysis Summary - {model_type.upper()} Model', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'manual_analysis_summary_{model_type}.png'), 
               dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, f'manual_analysis_summary_{model_type}.svg'), 
           bbox_inches='tight', format='svg')
    plt.close()

def plot_prediction_errors_over_time_flexible(csv_path, model_path, target_column,
                                            cation_name=None, all_cations=None, 
                                            batch_name=None, all_batches=None,
                                            time_steps=5, output_dir=None, time_conversion_factor=1.1):
    """
    Create a plot showing prediction errors over time - flexible version for all architectures
    Now uses CORRECT batch encoding for each time segment!
    """
    
    # Load data and model
    data = pd.read_csv(csv_path)
    feature_columns = [col for col in data.columns if col.startswith('Mean') and col != target_column]
    
    X = data[feature_columns].values
    y = data[target_column].values
    
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    
    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
    
    # Detect model architecture first
    input_size = len(feature_columns)
    model_type, params = detect_model_architecture(model_path)
    
    print(f"Model architecture detected: {model_type.upper()}")
    
    # Load the model
    if model_type == "batch_compatible":
        model = BatchCompatibleLSTMModel(input_size, params["combined_encoding_size"], dropout_rate=0.2).to(device)
        print(f"Using cation: {cation_name}")
        print("Will automatically use correct batch encoding for each time segment")
    elif model_type == "cation_only":
        model = CationOnlyLSTMModel(input_size, params["cation_size"], dropout_rate=0.2).to(device)
        print(f"Using cation: {cation_name}")
    else:
        model = SingleCationLSTMModel(input_size, dropout_rate=0.2).to(device)
        print("Single-cation model - no encoding needed")
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    
    # Generate predictions with CORRECT batch encodings
    predictions = []
    batch_assignments = []
    
    with torch.no_grad():
        for i in range(time_steps, len(X_scaled)):
            sequence = X_scaled[i-time_steps:i].reshape(1, time_steps, -1)
            x_tensor = torch.FloatTensor(sequence).to(device)
            
            # Determine which batch this index belongs to
            current_batch = get_batch_for_index(i, len(X_scaled))
            batch_assignments.append(current_batch)
            
            if model_type == "single_cation":
                pred_scaled = model(x_tensor).cpu().numpy()[0, 0]
            else:
                # Get correct encoding for this specific time point
                encoding_instance = get_encoding_for_batch(current_batch, cation_name, all_cations, all_batches)
                encoding_tensor = torch.FloatTensor(encoding_instance.reshape(1, -1)).to(device)
                pred_scaled = model(x_tensor, encoding_tensor).cpu().numpy()[0, 0]
            
            pred_original = scaler_y.inverse_transform([[pred_scaled]])[0, 0]
            predictions.append(pred_original)
    
    predictions = np.array(predictions)
    actual_values = y[time_steps:]
    errors = np.abs(actual_values - predictions)
    time_indices = np.arange(time_steps, len(y))
    real_times = time_indices * time_conversion_factor
    
    # Create the plot
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(15, 14))
    
    # 1. Actual vs Predicted values with batch boundaries
    ax1.plot(real_times, actual_values, label='Actual', color='blue', alpha=0.7, linewidth=1.5)
    ax1.plot(real_times, predictions, label='Predicted', color='red', alpha=0.7, linewidth=1.5)
    
    # Add vertical lines for batch boundaries
    batch_boundaries_real = [181 * time_conversion_factor, 363 * time_conversion_factor, 
                           545 * time_conversion_factor, 727 * time_conversion_factor]
    batch_colors = ['lightgray', 'lightblue', 'lightgreen', 'lightyellow', 'lightcoral']
    batch_labels = ['Batch 1', 'Batch 2', 'Batch 3', 'Batch 4', 'Batch 5']
    
    # Add background colors for each batch
    x_ranges = [0] + batch_boundaries_real + [real_times[-1]]
    for i in range(len(x_ranges) - 1):
        ax1.axvspan(x_ranges[i], x_ranges[i+1], alpha=0.2, color=batch_colors[i], label=batch_labels[i] if i < len(batch_labels) else f'Batch {i+1}')
    
    for boundary in batch_boundaries_real:
        if boundary < real_times[-1]:
            ax1.axvline(x=boundary, color='black', linestyle='--', alpha=0.5, linewidth=1)
    
    ax1.set_ylabel('Peak Intensity')
    ax1.set_title(f'Predictions vs Actual Values: {target_column} ({model_type.upper()} Model)\nWith Correct Batch Encoding Per Time Segment')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # 2. Absolute errors over time with batch information
    ax2.plot(real_times, errors, color='red', linewidth=1)
    ax2.fill_between(real_times, errors, alpha=0.3, color='red')
    
    # Add batch backgrounds
    for i in range(len(x_ranges) - 1):
        ax2.axvspan(x_ranges[i], x_ranges[i+1], alpha=0.1, color=batch_colors[i])
    
    for boundary in batch_boundaries_real:
        if boundary < real_times[-1]:
            ax2.axvline(x=boundary, color='black', linestyle='--', alpha=0.5, linewidth=1)
    
    ax2.set_ylabel('Absolute Error')
    ax2.set_title('Prediction Errors Over Time (with Batch Boundaries)')
    ax2.grid(True, alpha=0.3)
    
    # Highlight error spikes (top 5%)
    error_threshold = np.percentile(errors, 95)
    spike_mask = errors > error_threshold
    spike_times = real_times[spike_mask]
    spike_errors = errors[spike_mask]
    spike_batches = [batch_assignments[i] for i in range(len(batch_assignments)) if spike_mask[i]]
    
    ax2.scatter(spike_times, spike_errors, color='darkred', s=50, zorder=5, 
               label=f'Error Spikes (>{error_threshold:.4f})')
    ax2.axhline(y=error_threshold, color='darkred', linestyle='--', alpha=0.7, 
               label=f'95th Percentile: {error_threshold:.4f}')
    ax2.legend()
    
    # 3. Relative errors
    relative_errors = np.abs(errors / actual_values) * 100
    relative_errors[np.isinf(relative_errors)] = np.nan  # Handle division by zero
    
    ax3.plot(real_times, relative_errors, color='orange', linewidth=1)
    ax3.fill_between(real_times, relative_errors, alpha=0.3, color='orange')
    
    # Add batch backgrounds
    for i in range(len(x_ranges) - 1):
        ax3.axvspan(x_ranges[i], x_ranges[i+1], alpha=0.1, color=batch_colors[i])
    
    for boundary in batch_boundaries_real:
        if boundary < real_times[-1]:
            ax3.axvline(x=boundary, color='black', linestyle='--', alpha=0.5, linewidth=1)
            
    ax3.set_xlabel('Real Time (seconds)')
    ax3.set_ylabel('Relative Error (%)')
    ax3.set_title('Relative Prediction Errors Over Time (with Batch Boundaries)')
    ax3.grid(True, alpha=0.3)
    
    # Add annotations for the worst error spikes with batch info
    worst_spike_indices = np.argsort(errors)[-5:]  # Top 5 worst
    for idx in worst_spike_indices:
        actual_time = real_times[idx]
        actual_index = time_indices[idx]
        spike_batch = batch_assignments[idx] if idx < len(batch_assignments) else 'unknown'
        ax2.annotate(f'{actual_time:.1f}s\n{spike_batch}\n(idx {actual_index})', 
                    (actual_time, errors[idx]),
                    xytext=(10, 10), textcoords='offset points',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                    fontsize=8, ha='left')
    
    plt.tight_layout()
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        # Save PNG version
        png_filename = f'prediction_errors_timeline_{model_type}_correct_batches.png'
        plt.savefig(os.path.join(output_dir, png_filename), dpi=300, bbox_inches='tight')
        
        # Save SVG version
        svg_filename = f'prediction_errors_timeline_{model_type}_correct_batches.svg'
        plt.savefig(os.path.join(output_dir, svg_filename), 
                   bbox_inches='tight', format='svg')
        
        print(f"Timeline plots saved to: {output_dir}")
        print(f"  PNG: {png_filename}")
        print(f"  SVG: {svg_filename}")
    else:
        # Save PNG version
        png_filename = f'prediction_errors_timeline_{model_type}_correct_batches.png'
        plt.savefig(png_filename, dpi=300, bbox_inches='tight')
        
        # Save SVG version  
        svg_filename = f'prediction_errors_timeline_{model_type}_correct_batches.svg'
        plt.savefig(svg_filename, bbox_inches='tight', format='svg')
        
        print(f"Timeline plots saved to current directory:")
        print(f"  PNG: {png_filename}")
        print(f"  SVG: {svg_filename}")
    
    plt.show()
    
    plt.show()
    
    # Print summary statistics with batch breakdown
    print(f"\nERROR ANALYSIS SUMMARY ({model_type.upper()} Model with Correct Batch Encodings):")
    print(f"Average absolute error: {np.mean(errors):.6f}")
    print(f"Maximum error: {np.max(errors):.6f} at real time {real_times[np.argmax(errors)]:.1f}s (index {time_indices[np.argmax(errors)]})")
    print(f"95th percentile error: {error_threshold:.6f}")
    print(f"Number of error spikes (>95th percentile): {len(spike_times)}")
    print(f"Average relative error: {np.nanmean(relative_errors):.2f}%")
    
    # Batch-specific error statistics
    print(f"\nBatch-specific error statistics:")
    batch_errors = {}
    for i, batch in enumerate(batch_assignments):
        if batch not in batch_errors:
            batch_errors[batch] = []
        batch_errors[batch].append(errors[i])
    
    for batch in sorted(batch_errors.keys()):
        batch_err_array = np.array(batch_errors[batch])
        print(f"  {batch}: avg_error={np.mean(batch_err_array):.6f}, "
              f"max_error={np.max(batch_err_array):.6f}, "
              f"n_spikes={sum([b == batch for b in spike_batches])}")
    
    print(f"\nWorst error spike time points:")
    for i, idx in enumerate(worst_spike_indices[::-1]):  # Worst first
        actual_time = real_times[idx]
        actual_index = time_indices[idx]
        spike_batch = batch_assignments[idx] if idx < len(batch_assignments) else 'unknown'
        print(f"  {i+1}. Index {actual_index} (Real time {actual_time:.1f}s, {spike_batch}): error = {errors[idx]:.6f}")
    
    return time_indices, errors, time_indices[spike_mask]

# Utility functions
def create_output_directory(model_path, analysis_type="batch_compatible_time_analysis"):
    """Create output directory based on the model path"""
    peak_dir = os.path.dirname(model_path)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(peak_dir, f"{analysis_type}_{timestamp}")
    return output_dir

def find_available_columns(csv_path):
    """Find available columns in the CSV file"""
    try:
        data = pd.read_csv(csv_path)
        mean_columns = [col for col in data.columns if col.startswith('Mean')]
        print(f"Found {len(mean_columns)} Mean columns in {csv_path}")
        if mean_columns:
            print("Available columns:")
            for i, col in enumerate(mean_columns[:10]):  # Show first 10
                print(f"  {col}")
            if len(mean_columns) > 10:
                print(f"  ... and {len(mean_columns) - 10} more")
        return mean_columns
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return []
    
if __name__ == "__main__":
    # Configuration - UPDATE THESE PATHS FOR YOUR BATCH-TRAINED MODELS
    csv_path = '/Users/danielsinausia/Documents/Experiments/DS_00145/Reconstruction_based_on_CO_peak_in_eigenspectra/1-15/1101_to_3999/1-15_withoutbackground_correction_integrated_areas.csv'
    model_path = '/Users/danielsinausia/Documents/Paper Cations/LSTM/1-15_Na_08_splitinbatchessothatyouonlyaccountforthetransitionfromlessnegativetomorenegativeoverpotentials/peak_Mean_3520/LSTM_model_Mean_3520.pt'
    
    TIME_CONVERSION_FACTOR = 1.1  # Each index represents 1.1 seconds of real time
    
    # FOR BATCH-COMPATIBLE MODELS:
    cation_name = 'Na_raw_08'
    all_cations = ['Li_raw_08','Na_raw_08','K_raw_08','Cs_raw_08']
    all_batches = ['batch_1', 'batch_2', 'batch_3', 'batch_4', 'batch_5']

    # Create output directory
    output_base_dir = create_output_directory(model_path, "batch_compatible_time_analysis")
    print(f"Results will be saved to: {output_base_dir}")

    # Check available columns
    print("\nChecking available columns...")
    available_columns = find_available_columns(csv_path)
    if not available_columns:
        print("ERROR: No Mean columns found in CSV file!")
        sys.exit(1)

    # Find target column
    target_column = None
    if 'Mean_3520' in available_columns:
        target_column = 'Mean_3520'
    elif any('3520' in col for col in available_columns):
        target_column = next(col for col in available_columns if '3520' in col)
    else:
        target_column = available_columns[0]
        print(f"WARNING: Mean_3520 not found, using {target_column} instead")
    print(f"Using target column: {target_column}")
    print(f"Time conversion factor: {TIME_CONVERSION_FACTOR}x (index → seconds)")

    print("="*80)
    print("BATCH-COMPATIBLE TIME-SPECIFIC FEATURE IMPORTANCE ANALYSIS")
    print("WITH AUTOMATIC CORRECT BATCH ENCODING")
    print("="*80)

    # Step 1: Show prediction errors over time (helps user decide)
    print("\n1. Creating error timeline visualization with correct batch encodings...")
    timeline_output = os.path.join(output_base_dir, "timeline_analysis")
    os.makedirs(timeline_output, exist_ok=True)
    time_indices, errors, spike_indices = plot_prediction_errors_over_time_flexible(
        csv_path, model_path, target_column,
        cation_name, all_cations, None, all_batches,
        time_steps=5,
        output_dir=timeline_output,
        time_conversion_factor=TIME_CONVERSION_FACTOR
    )

    # Step 2: Ask user for analysis type
    analysis_type, manual_time_points = get_user_analysis_choice()

    # Step 3: Run selected analysis
    results = None
    if analysis_type == "automatic":
        print("\nRunning automatic error spike analysis...")
        spike_output = os.path.join(output_base_dir, "error_spike_analysis_automatic")
        results = analyze_single_experiment_timepoints_flexible(
            csv_path=csv_path,
            model_path=model_path,
            target_column=target_column,
            cation_name=cation_name,
            all_cations=all_cations,
            batch_name=None,
            all_batches=all_batches,
            error_threshold_percentile=95,
            max_analyses=10,
            time_steps=5,
            output_dir=spike_output,
            time_conversion_factor=TIME_CONVERSION_FACTOR
        )
    elif analysis_type == "manual":
        print("\nRunning manual time point analysis...")
        manual_output = os.path.join(output_base_dir, "manual_timepoint_analysis")
        results = analyze_manual_timepoints_flexible(
            csv_path=csv_path,
            model_path=model_path,
            target_column=target_column,
            manual_time_points=manual_time_points,
            cation_name=cation_name,
            all_cations=all_cations,
            batch_name=None,
            all_batches=all_batches,
            time_steps=5,
            output_dir=manual_output,
            time_conversion_factor=TIME_CONVERSION_FACTOR
        )

    # Final summary
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("="*80)
    print(f"\n📁 ALL RESULTS SAVED TO:")
    print(f"   {output_base_dir}")
    print(f"\n🤖 Model Architecture: Automatically detected and handled")
    print(f"🎯 Batch Encoding: AUTOMATICALLY uses correct batch for each time segment!")
    print(f"📊 Interactive mode: User chose '{analysis_type}' analysis")

    if results:
        model_type = next(iter(results.values())).get('model_type', 'unknown')
        print(f"✅ Detected and analyzed {model_type.upper()} model")
        print(f"🔍 Analyzed {len(results)} time points successfully")
        if model_type == "batch_compatible":
            spike_batches = [result.get('batch_used', 'unknown') for result in results.values()]
            batch_spike_counts = pd.Series(spike_batches).value_counts()
            print(f"📊 Error/spike distribution by batch: {batch_spike_counts.to_dict()}")
    else:
        print("❌ No results were generated. Check inputs and try again.")
    
    
    
