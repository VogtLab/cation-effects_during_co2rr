'''

I forgot, but I think that the difference between BA2 and BA is that BA2 is for outputs from AA2 and BA for AA. Not sure though, so check the difference with AI
Check further instructions in BA

'''



import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
import seaborn as sns
import os
from datetime import datetime
import matplotlib as mpl

mpl.use('SVG')

# Set font settings for better compatibility with SVG text
mpl.rcParams['svg.fonttype'] = 'none' 

# Set plotting style for prettier figures
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_context("paper", font_scale=1.5)

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# Set device
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Define LSTM model class (must match the original model architecture)
class CationLSTMModel(nn.Module):
    def __init__(self, input_size, cation_size, hidden_size1=64, hidden_size2=32, output_size=1, dropout_rate=0.3):
        super(CationLSTMModel, self).__init__()
        # Add dropout for regularization
        self.lstm1 = nn.LSTM(input_size, hidden_size1, batch_first=True)
        self.dropout1 = nn.Dropout(dropout_rate)
        
        self.lstm2 = nn.LSTM(hidden_size1, hidden_size2, batch_first=True)
        self.dropout2 = nn.Dropout(dropout_rate)
        
        # Combine LSTM output with cation encoding
        self.fc1 = nn.Linear(hidden_size2 + cation_size, 16)
        self.relu = nn.ReLU()
        self.dropout3 = nn.Dropout(dropout_rate/2)  # Less dropout on final layers
        self.fc2 = nn.Linear(16, output_size)
        
    def forward(self, x, cation):
        # Process sequence with LSTM
        lstm1_out, _ = self.lstm1(x)
        lstm1_out = self.dropout1(lstm1_out)
        
        lstm2_out, _ = self.lstm2(lstm1_out)
        lstm2_out = self.dropout2(lstm2_out)
        
        # Get the output from the last time step
        lstm_out = lstm2_out[:, -1, :]
        
        # Concatenate LSTM output with cation encoding
        combined = torch.cat((lstm_out, cation), dim=1)
        
        # Process through fully connected layers
        x = self.relu(self.fc1(combined))
        x = self.dropout3(x)
        x = self.fc2(x)
        
        return x

def prepare_data_for_lstm_with_cation(X, y, cation_encoding, time_steps=5):
    """
    Prepare data for LSTM by creating sequences of time_steps length
    X: input features (all peaks except the target peak)
    y: target values (the peak being predicted)
    cation_encoding: one-hot encoded cation identity
    time_steps: number of time steps to include in each sequence
    """
    X_seq, y_seq = [], []
    for i in range(len(X) - time_steps):
        # Create a sequence with all peaks
        seq = X[i:i+time_steps].copy()
        
        # Add sequence to collection
        X_seq.append(seq)
        y_seq.append(y[i+time_steps])
    
    # Convert to numpy arrays
    X_seq_np = np.array(X_seq)
    y_seq_np = np.array(y_seq)
    
    # Create array of cation encodings repeated for each sequence
    cation_repeated = np.tile(cation_encoding, (len(X_seq_np), 1))
    
    return X_seq_np, y_seq_np, cation_repeated

def load_and_validate_model():
    """
    Load trained model and validate against real data
    """
    # Configuration
    model_path = '/Users/danielsinausia/Documents/Paper Cations/LSTM/1-15_Na_08/peak_Mean_2055/LSTM_model_Mean_2055.pt'
    data_path = '/Users/danielsinausia/Documents/Experiments/DS_00145/Reconstruction_based_on_CO_peak_in_eigenspectra/1-15/1101_to_3999/1-15_withoutbackground_correction_integrated_areas.csv'
    target_peak = 'Mean 2055'  # The peak we want to predict (note: space not underscore)
    cation = 'Na_08'  # The cation for this experiment
    time_steps = 5
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f'/Users/danielsinausia/Documents/Paper Cations/LSTM/validation_{cation}_{target_peak}_{timestamp}'
    os.makedirs(output_dir, exist_ok=True)
    
    # Load the data
    print(f"Loading data from: {data_path}")
    data = pd.read_csv(data_path)
    print(f"Data shape: {data.shape}")
    
    # Find all peak columns
    peak_columns = [col for col in data.columns if col.startswith('Mean')]
    print(f"Found {len(peak_columns)} peak columns")
    print(f"Peak columns: {peak_columns[:5]}...")  # Show first 5 for verification
    
    # Check if target peak exists
    if target_peak not in peak_columns:
        print(f"Warning: Target peak {target_peak} not found in data!")
        print(f"Available peaks: {peak_columns}")
        return
    
    # Separate target peak and feature peaks
    feature_peaks = [peak for peak in peak_columns if peak != target_peak]
    print(f"Using {len(feature_peaks)} features to predict {target_peak}")
    
    # Extract features and target
    X = data[feature_peaks].values
    y = data[target_peak].values
    
    # Create cation encoding (must match exactly what was used during training)
    # Based on the error, the model expects 33 features total for fc1.weight
    # fc1.weight shape is [16, hidden_size2 + cation_size] = [16, 32 + cation_size]
    # So: 33 = 32 + 1, meaning cation_size = 1 during training
    # This suggests only one cation was used during training, or binary encoding was used
    
    # Let's try with just the current cation (single value, not one-hot)
    # But first, let's determine the correct approach by checking dimensions
    
    # If the saved fc1.weight is [16, 33] and lstm2 hidden_size is 32,
    # then cation_size during training was 1
    
    # Try simple encoding: just use a single value for the cation
    cation_encoded = np.array([[1.0]])  # Simple single value encoding
    cation_size = 1
    
    # Scale the data (using the same approach as training)
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    
    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
    
    # Prepare sequences
    X_seq, y_seq, cation_seq = prepare_data_for_lstm_with_cation(
        X_scaled, y_scaled, cation_encoded[0], time_steps
    )
    
    print(f"Created {len(X_seq)} sequences for prediction")
    
    # Load the trained model
    print(f"Loading model from: {model_path}")
    input_size = X_seq.shape[2]
    print(f"Input size: {input_size}, Cation size: {cation_size}")
    
    model = CationLSTMModel(input_size, cation_size, dropout_rate=0.2).to(device)
    
    try:
        state_dict = torch.load(model_path, map_location=device)
        
        # Print model architecture info for debugging
        print("Model state dict keys and shapes:")
        for key, tensor in state_dict.items():
            print(f"  {key}: {tensor.shape}")
        
        model.load_state_dict(state_dict)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("\nTrying alternative cation encoding approaches...")
        
        # Alternative 1: Try with 4 cation types (Li, Na, K, Cs)
        try:
            print("Trying with 4 cation one-hot encoding...")
            cation_types_simple = ['Li', 'Na', 'K', 'Cs']
            cation_encoder_simple = OneHotEncoder(sparse_output=False)
            cation_encoder_simple.fit(np.array(cation_types_simple).reshape(-1, 1))
            cation_encoded_alt = cation_encoder_simple.transform([['Na']])
            cation_size_alt = cation_encoded_alt.shape[1]
            
            model_alt = CationLSTMModel(input_size, cation_size_alt, dropout_rate=0.2).to(device)
            model_alt.load_state_dict(state_dict)
            print(f"Success with 4-cation encoding! Cation size: {cation_size_alt}")
            
            # Update variables for successful loading
            model = model_alt
            cation_encoded = cation_encoded_alt
            cation_size = cation_size_alt
            
        except Exception as e2:
            print(f"4-cation encoding failed: {e2}")
            
            # Alternative 2: Try to infer the correct cation size from the saved model
            try:
                print("Trying to infer cation size from saved model...")
                fc1_weight_shape = state_dict['fc1.weight'].shape
                expected_input_size = fc1_weight_shape[1]  # Should be hidden_size2 + cation_size
                hidden_size2 = 32  # From our model definition
                inferred_cation_size = expected_input_size - hidden_size2
                
                print(f"Inferred cation size: {inferred_cation_size}")
                
                if inferred_cation_size > 0:
                    # Create appropriate cation encoding
                    if inferred_cation_size == 1:
                        cation_encoded_inferred = np.array([[1.0]])
                    else:
                        # Create one-hot encoding with the inferred size
                        cation_encoded_inferred = np.zeros((1, inferred_cation_size))
                        cation_encoded_inferred[0, 1] = 1  # Assuming Na is index 1
                    
                    model_inferred = CationLSTMModel(input_size, inferred_cation_size, dropout_rate=0.2).to(device)
                    model_inferred.load_state_dict(state_dict)
                    print("Success with inferred cation size!")
                    
                    # Update variables
                    model = model_inferred
                    cation_encoded = cation_encoded_inferred
                    cation_size = inferred_cation_size
                else:
                    print("Could not infer valid cation size")
                    return
                    
            except Exception as e3:
                print(f"Cation size inference failed: {e3}")
                return
    
    # Set model to evaluation mode
    model.eval()
    
    # Make predictions
    print("Making predictions...")
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X_seq).to(device)
        cation_tensor = torch.FloatTensor(cation_seq).to(device)
        
        predictions_scaled = model(X_tensor, cation_tensor)
        predictions_scaled = predictions_scaled.cpu().numpy().flatten()
    
    # Convert predictions back to original scale
    predictions_original = scaler_y.inverse_transform(predictions_scaled.reshape(-1, 1)).flatten()
    y_true_original = scaler_y.inverse_transform(y_seq.reshape(-1, 1)).flatten()
    
    # Calculate metrics
    from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
    
    mse = mean_squared_error(y_true_original, predictions_original)
    r2 = r2_score(y_true_original, predictions_original)
    mae = mean_absolute_error(y_true_original, predictions_original)
    
    print(f"\nValidation Results:")
    print(f"R² Score: {r2:.4f}")
    print(f"MSE: {mse:.4f}")
    print(f"MAE: {mae:.4f}")
    
    # Create time indices for plotting (accounting for the time_steps offset)
    time_indices = np.arange(time_steps, len(data)) * 1.1  # Multiply by 1.1
    
    # Plot time series comparison
    plt.figure(figsize=(16, 10), dpi=300)
    
    # Plot full time series
    plt.subplot(2, 1, 1)
    plt.plot(np.arange(len(data)) * 1.1, data[target_peak].values, 
             '#4A90E2', linewidth=2, label='Full Real Data', alpha=0.7)
    plt.plot(time_indices, y_true_original, 
             '#2E5984', linewidth=2.5, label='Real Data (Prediction Range)')
    plt.plot(time_indices, predictions_original, 
             '#87CEEB', linewidth=2.5, linestyle='--', label='LSTM Predictions')
    
    plt.title(f'Time Series Prediction: {target_peak} ({cation})', fontsize=16, pad=15)
    plt.xlabel('Time Point', fontsize=14)
    plt.ylabel('Peak Intensity', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.xlim(np.min(np.arange(len(data)) * 1.1), np.max(np.arange(len(data)) * 1.1))
    
    # Plot zoomed prediction comparison
    plt.subplot(2, 1, 2)
    plt.plot(time_indices, y_true_original, 
             '#2E5984', linewidth=2.5, label='Real Data', marker='o', markersize=4)
    plt.plot(time_indices, predictions_original, 
             '#87CEEB', linewidth=2.5, linestyle='--', label='LSTM Predictions', marker='s', markersize=4)
    
    plt.title('Prediction vs Reality (Detailed View)', fontsize=16, pad=15)
    plt.xlabel('Time Point', fontsize=14)
    plt.ylabel('Peak Intensity', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.xlim(np.min(time_indices), np.max(time_indices))
    
    # Add metrics as text
    textstr = f'R² = {r2:.4f}\nMSE = {mse:.4f}\nMAE = {mae:.4f}'
    props = dict(boxstyle='round', facecolor='white', alpha=0.8)
    plt.text(0.02, 0.98, textstr, transform=plt.gca().transAxes, fontsize=12,
             verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'time_series_comparison_{target_peak}.png'), 
                bbox_inches='tight', dpi=300)
    plt.savefig(os.path.join(output_dir, f'time_series_comparison_{target_peak}.svg'), 
                bbox_inches='tight', format='svg')
    plt.show()
    
    # Plot prediction scatter plot
    plt.figure(figsize=(10, 8), dpi=300)
    plt.scatter(y_true_original, predictions_original, alpha=0.7, s=60, 
                c=time_indices, cmap='Blues', edgecolors='white', linewidth=0.8)
    
    # Add perfect prediction line
    min_val = min(np.min(y_true_original), np.min(predictions_original))
    max_val = max(np.max(y_true_original), np.max(predictions_original))
    plt.plot([min_val, max_val], [min_val, max_val], '#2E5984', linewidth=2.5, 
             label='Perfect Prediction', linestyle='--')
    
    plt.xlabel('Real Values', fontsize=14)
    plt.ylabel('Predicted Values', fontsize=14)
    plt.title(f'Prediction Accuracy: {target_peak} ({cation})', fontsize=16, pad=15)
    
    # Add colorbar
    cbar = plt.colorbar()
    cbar.set_label('Time Point', fontsize=12)
    
    # Add metrics
    textstr = f'R² = {r2:.4f}\nMSE = {mse:.4f}\nMAE = {mae:.4f}'
    props = dict(boxstyle='round', facecolor='white', alpha=0.8)
    plt.text(0.05, 0.95, textstr, transform=plt.gca().transAxes, fontsize=12,
             verticalalignment='top', bbox=props)
    
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim(min_val, max_val)
    plt.ylim(min_val, max_val)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'prediction_scatter_{target_peak}.png'), 
                bbox_inches='tight', dpi=300)
    plt.savefig(os.path.join(output_dir, f'prediction_scatter_{target_peak}.svg'), 
                bbox_inches='tight', format='svg')
    plt.show()
    
    # Calculate normalized values for comparison
    
    # Normalize real and predicted values to [0, 1] range using MinMaxScaler
    # This is appropriate since these are always positive peak intensities
    normalizer = MinMaxScaler()
    
    # Fit normalizer on combined data to ensure same scale
    combined_data = np.concatenate([y_true_original, predictions_original]).reshape(-1, 1)
    normalizer.fit(combined_data)
    
    y_true_normalized = normalizer.transform(y_true_original.reshape(-1, 1)).flatten()
    predictions_normalized = normalizer.transform(predictions_original.reshape(-1, 1)).flatten()
    
    # Calculate differences
    normalized_difference = y_true_normalized - predictions_normalized  # This can be negative
    residuals = y_true_original - predictions_original  # This can be negative
    
    # For proper comparison of residuals/differences, normalize by the data range instead
    data_range = np.max(y_true_original) - np.min(y_true_original)
    residuals_normalized_by_range = residuals / data_range
    
    # Alternative: normalize by standard deviation (z-score approach)
    residuals_normalized_by_std = residuals / np.std(y_true_original)
    
    # Calculate first derivatives
    real_derivative = np.gradient(y_true_original)
    predicted_derivative = np.gradient(predictions_original)
    difference_derivative = np.gradient(residuals)  # First derivative of the difference
    normalized_difference_derivative = np.gradient(normalized_difference)  # First derivative of normalized difference
    range_normalized_difference_derivative = np.gradient(residuals_normalized_by_range)  # Better approach
    
    # Plot normalized comparison and residuals
    plt.figure(figsize=(16, 12), dpi=300)
    
    # Subplot 1: Normalized time series comparison
    plt.subplot(2, 2, 1)
    plt.plot(time_indices, y_true_normalized, '#2E5984', linewidth=2.5, 
             label='Normalized Real Data', marker='o', markersize=3, alpha=0.8)
    plt.plot(time_indices, predictions_normalized, '#87CEEB', linewidth=2.5, linestyle='--',
             label='Normalized Predictions', marker='s', markersize=3, alpha=0.8)
    plt.xlabel('Time Point', fontsize=12)
    plt.ylabel('Normalized Intensity [0-1]', fontsize=12)
    plt.title('Normalized Real vs Predicted Values', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.xlim(np.min(time_indices), np.max(time_indices))
    
    # Subplot 2: Normalized difference over time
    plt.subplot(2, 2, 2)
    plt.plot(time_indices, normalized_difference, '#6BB6FF', linewidth=2.5, alpha=0.8, 
             label='Difference (Normalized Data)')
    plt.plot(time_indices, residuals_normalized_by_range, '#4A90E2', linewidth=2, alpha=0.8,
             label='Residuals / Data Range')
    plt.axhline(y=0, color='#2E5984', linestyle='--', linewidth=2)
    plt.xlabel('Time Point', fontsize=12)
    plt.ylabel('Normalized Difference', fontsize=12)
    plt.title('Normalized Differences Comparison', fontsize=14)
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.xlim(np.min(time_indices), np.max(time_indices))
    
    # Add statistics text for both normalization approaches
    norm_diff_mean = np.mean(normalized_difference)
    norm_diff_std = np.std(normalized_difference)
    norm_diff_mae = np.mean(np.abs(normalized_difference))
    
    range_norm_mean = np.mean(residuals_normalized_by_range)
    range_norm_std = np.std(residuals_normalized_by_range)
    range_norm_mae = np.mean(np.abs(residuals_normalized_by_range))
    
    textstr = f'Norm. Diff: μ={norm_diff_mean:.3f}, σ={norm_diff_std:.3f}\nRange Norm: μ={range_norm_mean:.3f}, σ={range_norm_std:.3f}'
    props = dict(boxstyle='round', facecolor='white', alpha=0.8)
    plt.text(0.02, 0.98, textstr, transform=plt.gca().transAxes, fontsize=9,
             verticalalignment='top', bbox=props)
    
    # Subplot 3: Original residuals
    plt.subplot(2, 2, 3)
    plt.plot(time_indices, residuals, '#4A90E2', linewidth=2, alpha=0.8)
    plt.axhline(y=0, color='#2E5984', linestyle='--', linewidth=2)
    plt.xlabel('Time Point', fontsize=12)
    plt.ylabel('Original Residual\n(Real - Predicted)', fontsize=12)
    plt.title('Original Scale Residuals vs Time', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.xlim(np.min(time_indices), np.max(time_indices))
    
    # Subplot 4: Histogram comparison of differences
    plt.subplot(2, 2, 4)
    plt.hist(normalized_difference, bins=20, alpha=0.7, color='#6BB6FF', 
             edgecolor='#2E5984', linewidth=1, label='Normalized Difference')
    plt.hist(residuals_normalized_by_range, bins=20, alpha=0.6, color='#87CEEB', 
             edgecolor='#2E5984', linewidth=1, label='Range-Normalized Residuals')
    plt.xlabel('Difference Value', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Distribution Comparison', fontsize=14)
    plt.axvline(x=0, color='#2E5984', linestyle='--', linewidth=2)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'normalized_comparison_{target_peak}.png'), 
                bbox_inches='tight', dpi=300)
    plt.savefig(os.path.join(output_dir, f'normalized_comparison_{target_peak}.svg'), 
                bbox_inches='tight', format='svg')
    plt.show()
    
    # New plot: First derivatives analysis
    plt.figure(figsize=(16, 12), dpi=300)
    
    # Subplot 1: Original and predicted time series with their derivatives
    plt.subplot(2, 2, 1)
    plt.plot(time_indices, y_true_original, '#2E5984', linewidth=2.5, 
             label='Real Data', alpha=0.8)
    plt.plot(time_indices, predictions_original, '#87CEEB', linewidth=2.5, linestyle='--',
             label='Predicted Data', alpha=0.8)
    plt.xlabel('Time Point', fontsize=12)
    plt.ylabel('Peak Intensity', fontsize=12)
    plt.title('Original Data and Predictions', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.xlim(np.min(time_indices), np.max(time_indices))
    
    # Subplot 2: First derivatives comparison
    plt.subplot(2, 2, 2)
    plt.plot(time_indices, real_derivative, '#2E5984', linewidth=2.5, 
             label='Real Data Derivative', alpha=0.8)
    plt.plot(time_indices, predicted_derivative, '#87CEEB', linewidth=2.5, linestyle='--',
             label='Predicted Data Derivative', alpha=0.8)
    plt.axhline(y=0, color='#708090', linestyle='-', linewidth=1, alpha=0.5)
    plt.xlabel('Time Point', fontsize=12)
    plt.ylabel('First Derivative', fontsize=12)
    plt.title('First Derivatives Comparison', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.xlim(np.min(time_indices), np.max(time_indices))
    
    # Subplot 3: First derivative of the difference (residuals)
    plt.subplot(2, 2, 3)
    plt.plot(time_indices, difference_derivative, '#6BB6FF', linewidth=2.5, alpha=0.8)
    plt.axhline(y=0, color='#2E5984', linestyle='--', linewidth=2)
    plt.xlabel('Time Point', fontsize=12)
    plt.ylabel('First Derivative of\nResiduals', fontsize=12)
    plt.title('First Derivative of Difference\n(Rate of Error Change)', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.xlim(np.min(time_indices), np.max(time_indices))
    
    # Add statistics for derivative of difference
    deriv_mean = np.mean(difference_derivative)
    deriv_std = np.std(difference_derivative)
    deriv_mae = np.mean(np.abs(difference_derivative))
    
    textstr = f'Mean: {deriv_mean:.4f}\nStd: {deriv_std:.4f}\nMAE: {deriv_mae:.4f}'
    props = dict(boxstyle='round', facecolor='white', alpha=0.8)
    plt.text(0.02, 0.98, textstr, transform=plt.gca().transAxes, fontsize=10,
             verticalalignment='top', bbox=props)
    
    # Subplot 4: First derivative of normalized difference
    plt.subplot(2, 2, 4)
    plt.plot(time_indices, normalized_difference_derivative, '#4A90E2', linewidth=2.5, alpha=0.8,
             label='Derivative of Norm. Diff.')
    plt.plot(time_indices, range_normalized_difference_derivative, '#6BB6FF', linewidth=2, alpha=0.8,
             label='Derivative of Range-Norm. Residuals')
    plt.axhline(y=0, color='#2E5984', linestyle='--', linewidth=2)
    plt.xlabel('Time Point', fontsize=12)
    plt.ylabel('First Derivative of\nNormalized Differences', fontsize=12)
    plt.title('Derivatives of Normalized Differences', fontsize=14)
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.xlim(np.min(time_indices), np.max(time_indices))
    
    # Add statistics for derivatives
    deriv_mean = np.mean(difference_derivative)
    deriv_std = np.std(difference_derivative)
    deriv_mae = np.mean(np.abs(difference_derivative))
    
    norm_deriv_mean = np.mean(normalized_difference_derivative)
    norm_deriv_std = np.std(normalized_difference_derivative)
    norm_deriv_mae = np.mean(np.abs(normalized_difference_derivative))
    
    range_norm_deriv_mean = np.mean(range_normalized_difference_derivative)
    range_norm_deriv_std = np.std(range_normalized_difference_derivative)
    range_norm_deriv_mae = np.mean(np.abs(range_normalized_difference_derivative))
    
    textstr = f'Range-Norm Deriv:\nμ={range_norm_deriv_mean:.4f}\nσ={range_norm_deriv_std:.4f}'
    props = dict(boxstyle='round', facecolor='white', alpha=0.8)
    plt.text(0.02, 0.98, textstr, transform=plt.gca().transAxes, fontsize=9,
             verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'derivatives_analysis_{target_peak}.png'), 
                bbox_inches='tight', dpi=300)
    plt.savefig(os.path.join(output_dir, f'derivatives_analysis_{target_peak}.svg'), 
                bbox_inches='tight', format='svg')
    plt.show()
    
    # New plot: Combined real, predicted, and residuals with dual y-axis
    fig, ax1 = plt.subplots(figsize=(14, 8), dpi=300)
    
    # Plot real and predicted data on left y-axis
    line1 = ax1.plot(time_indices, y_true_original, '#2E5984', linewidth=2.5, 
                     label='Real Data', alpha=0.9)
    line2 = ax1.plot(time_indices, predictions_original, '#E85D75', linewidth=2.5, 
                     linestyle='--', label='Predicted Data', alpha=0.9)
    
    ax1.set_xlabel('Time Point', fontsize=14)
    ax1.set_ylabel('Peak Intensity', fontsize=14, color='#2E5984')
    ax1.tick_params(axis='y', labelcolor='#2E5984')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(np.min(time_indices), np.max(time_indices))
    
    # Create second y-axis for residuals
    ax2 = ax1.twinx()
    line3 = ax2.plot(time_indices, residuals, '#2ECC71', linewidth=2.5, 
                     label='Residuals', alpha=0.8)
    ax2.axhline(y=0, color='#7F8C8D', linestyle=':', linewidth=2, alpha=0.7)
    
    ax2.set_ylabel('Residuals (Real - Predicted)', fontsize=14, color='#2ECC71')
    ax2.tick_params(axis='y', labelcolor='#2ECC71')
    
    # Combine legends from both axes
    lines = line1 + line2 + line3
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper right', fontsize=12, frameon=True, 
               facecolor='white', framealpha=0.9)
    
    # Add title and metrics
    plt.title(f'Combined Analysis: Real vs Predicted with Residuals\n{target_peak} ({cation})', 
              fontsize=16, pad=20)
    
    # Add metrics text box
    textstr = f'R² = {r2:.4f}\nMSE = {mse:.4f}\nMAE = {mae:.4f}'
    props = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='#2E5984')
    ax1.text(0.02, 0.98, textstr, transform=ax1.transAxes, fontsize=12,
             verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'combined_analysis_{target_peak}.png'), 
                bbox_inches='tight', dpi=300)
    plt.savefig(os.path.join(output_dir, f'combined_analysis_{target_peak}.svg'), 
                bbox_inches='tight', format='svg')
    plt.show()
    
    # Additional plot: Side-by-side normalized scatter comparison
    plt.figure(figsize=(16, 6), dpi=300)
    
    # Subplot 1: Original scale scatter
    plt.subplot(1, 2, 1)
    plt.scatter(y_true_original, predictions_original, alpha=0.7, s=60, 
                c=time_indices, cmap='Blues', edgecolors='white', linewidth=0.8)
    
    min_val = min(np.min(y_true_original), np.min(predictions_original))
    max_val = max(np.max(y_true_original), np.max(predictions_original))
    plt.plot([min_val, max_val], [min_val, max_val], '#2E5984', linewidth=2.5, 
             label='Perfect Prediction', linestyle='--')
    
    plt.xlabel('Real Values (Original Scale)', fontsize=12)
    plt.ylabel('Predicted Values (Original Scale)', fontsize=12)
    plt.title('Original Scale Comparison', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim(min_val, max_val)
    plt.ylim(min_val, max_val)
    
    # Subplot 2: Normalized scale scatter
    plt.subplot(1, 2, 2)
    scatter = plt.scatter(y_true_normalized, predictions_normalized, alpha=0.7, s=60, 
                         c=time_indices, cmap='Blues', edgecolors='white', linewidth=0.8)
    
    plt.plot([0, 1], [0, 1], '#2E5984', linewidth=2.5, label='Perfect Prediction', linestyle='--')
    
    plt.xlabel('Real Values (Normalized [0-1])', fontsize=12)
    plt.ylabel('Predicted Values (Normalized [0-1])', fontsize=12)
    plt.title('Normalized Scale Comparison', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    
    # Add shared colorbar
    plt.tight_layout()
    cbar = plt.colorbar(scatter, ax=plt.gcf().get_axes())
    cbar.set_label('Time Point', fontsize=12)
    
    plt.savefig(os.path.join(output_dir, f'scale_comparison_scatter_{target_peak}.png'), 
                bbox_inches='tight', dpi=300)
    plt.savefig(os.path.join(output_dir, f'scale_comparison_scatter_{target_peak}.svg'), 
                bbox_inches='tight', format='svg')
    plt.show()
    
    # Save results to CSV (including normalized values and derivatives)
    results_df = pd.DataFrame({
        'Time_Point': time_indices,
        'Real_Value': y_true_original,
        'Predicted_Value': predictions_original,
        'Real_Normalized': y_true_normalized,
        'Predicted_Normalized': predictions_normalized,
        'Residual_Original': residuals,
        'Residual_Normalized_by_Range': residuals_normalized_by_range,
        'Residual_Normalized_by_Std': residuals_normalized_by_std,
        'Residual_Normalized_Difference': normalized_difference,
        'Absolute_Error_Original': np.abs(residuals),
        'Absolute_Error_Range_Normalized': np.abs(residuals_normalized_by_range),
        'Real_Derivative': real_derivative,
        'Predicted_Derivative': predicted_derivative,
        'Difference_Derivative': difference_derivative,
        'Normalized_Difference_Derivative': normalized_difference_derivative,
        'Range_Normalized_Difference_Derivative': range_normalized_difference_derivative
    })
    
    results_df.to_csv(os.path.join(output_dir, f'prediction_results_{target_peak}.csv'), 
                     index=False)
    
    # Save summary statistics
    with open(os.path.join(output_dir, f'validation_summary_{target_peak}.txt'), 'w') as f:
        f.write(f"LSTM Model Validation Summary\n")
        f.write(f"{'='*50}\n\n")
        f.write(f"Model: {model_path}\n")
        f.write(f"Data: {data_path}\n")
        f.write(f"Target Peak: {target_peak}\n")
        f.write(f"Cation: {cation}\n")
        f.write(f"Time Steps: {time_steps}\n\n")
        f.write(f"Performance Metrics:\n")
        f.write(f"R² Score: {r2:.6f}\n")
        f.write(f"Mean Squared Error: {mse:.6f}\n")
        f.write(f"Mean Absolute Error: {mae:.6f}\n")
        f.write(f"Root Mean Squared Error: {np.sqrt(mse):.6f}\n\n")
        f.write(f"Normalized Difference Statistics:\n")
        f.write(f"Mean Normalized Difference: {norm_diff_mean:.6f}\n")
        f.write(f"Std Normalized Difference: {norm_diff_std:.6f}\n")
        f.write(f"Mean Absolute Normalized Difference: {norm_diff_mae:.6f}\n")
        f.write(f"Mean Range-Normalized Residual: {range_norm_mean:.6f}\n")
        f.write(f"Std Range-Normalized Residual: {range_norm_std:.6f}\n")
        f.write(f"Mean Absolute Range-Normalized Residual: {range_norm_mae:.6f}\n\n")
        f.write(f"First Derivative Statistics:\n")
        f.write(f"Mean Difference Derivative: {deriv_mean:.6f}\n")
        f.write(f"Std Difference Derivative: {deriv_std:.6f}\n")
        f.write(f"Mean Absolute Difference Derivative: {deriv_mae:.6f}\n")
        f.write(f"Mean Range-Normalized Difference Derivative: {range_norm_deriv_mean:.6f}\n")
        f.write(f"Std Range-Normalized Difference Derivative: {range_norm_deriv_std:.6f}\n")
        f.write(f"Mean Absolute Range-Normalized Difference Derivative: {range_norm_deriv_mae:.6f}\n\n")
        f.write(f"Data Statistics:\n")
        f.write(f"Number of predictions: {len(predictions_original)}\n")
        f.write(f"Real data range: {np.min(y_true_original):.4f} to {np.max(y_true_original):.4f}\n")
        f.write(f"Predicted data range: {np.min(predictions_original):.4f} to {np.max(predictions_original):.4f}\n")
        f.write(f"Mean residual: {np.mean(residuals):.6f}\n")
        f.write(f"Std residual: {np.std(residuals):.6f}\n")
    
    print(f"\nValidation complete! Results saved to: {output_dir}")
    
    return {
        'r2': r2,
        'mse': mse,
        'mae': mae,
        'predictions': predictions_original,
        'real_values': y_true_original,
        'predictions_normalized': predictions_normalized,
        'real_values_normalized': y_true_normalized,
        'residuals': residuals,
        'normalized_difference': normalized_difference,
        'normalized_difference_stats': {
            'mean': norm_diff_mean,
            'std': norm_diff_std,
            'mae': norm_diff_mae
        },
        'derivative_stats': {
            'difference_derivative_mean': deriv_mean,
            'difference_derivative_std': deriv_std,
            'difference_derivative_mae': deriv_mae,
            'normalized_difference_derivative_mean': norm_deriv_mean,
            'normalized_difference_derivative_std': norm_deriv_std,
            'normalized_difference_derivative_mae': norm_deriv_mae,
            'range_normalized_difference_derivative_mean': range_norm_deriv_mean,
            'range_normalized_difference_derivative_std': range_norm_deriv_std,
            'range_normalized_difference_derivative_mae': range_norm_deriv_mae
        },
        'output_dir': output_dir
    }

if __name__ == "__main__":
    print("Starting LSTM model validation...")
    results = load_and_validate_model()
    if results:
        print("Validation completed successfully!")
    else:
        print("Validation failed!")
