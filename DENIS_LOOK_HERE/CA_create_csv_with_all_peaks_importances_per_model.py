import pandas as pd
import numpy as np
import os
import glob
from pathlib import Path

def create_complete_peak_network(analysis_directory, output_filename="complete_peak_network_data.csv", 
                                min_importance_threshold=0.0, max_connections_per_peak=None):
    """
    Create a complete peak network CSV file showing all connections between FTIR peaks
    based on feature importance values from LSTM analysis.
    
    Parameters:
    -----------
    analysis_directory : str
        Path to the directory containing the LSTM analysis results
        (e.g., '/Users/danielsinausia/Documents/Paper Cations/LSTM/1-15_Cs_08')
    output_filename : str
        Name of the output CSV file (default: "complete_peak_network_data.csv")
    min_importance_threshold : float
        Minimum importance value to include in the network (default: 0.0)
    max_connections_per_peak : int or None
        Maximum number of connections per peak (None for all connections)
    
    Returns:
    --------
    pd.DataFrame
        DataFrame containing the complete network data
    """
    
    print(f"Analyzing directory: {analysis_directory}")
    
    # Find all peak directories (they should start with "peak_")
    peak_dirs = glob.glob(os.path.join(analysis_directory, "peak_*"))
    
    if not peak_dirs:
        print("No peak directories found! Make sure the analysis has been run.")
        return None
    
    print(f"Found {len(peak_dirs)} peak directories")
    
    # List to store all network connections
    all_connections = []
    
    # Process each peak directory
    for peak_dir in peak_dirs:
        # Extract the peak name from directory name
        peak_name = os.path.basename(peak_dir).replace("peak_", "").replace("_", " ")
        
        # Look for feature importance CSV file
        importance_file = os.path.join(peak_dir, "feature_importance.csv")
        
        if not os.path.exists(importance_file):
            print(f"Warning: No feature_importance.csv found in {peak_dir}")
            continue
        
        try:
            # Read the feature importance data
            importance_df = pd.read_csv(importance_file)
            
            print(f"Processing {peak_name}: {len(importance_df)} features")
            
            # Filter by importance threshold
            filtered_df = importance_df[importance_df['Importance'] >= min_importance_threshold]
            
            # Sort by importance (descending)
            filtered_df = filtered_df.sort_values('Importance', ascending=False)
            
            # Limit connections if specified
            if max_connections_per_peak is not None:
                filtered_df = filtered_df.head(max_connections_per_peak)
            
            # Create network connections
            for _, row in filtered_df.iterrows():
                source_peak = row['Feature']
                target_peak = peak_name
                importance = row['Importance']
                
                # Only add if importance is positive (meaningful relationship)
                if importance > 0:
                    all_connections.append({
                        'source': source_peak,
                        'target': target_peak,
                        'weight': importance,
                        'importance_rank': len(all_connections) + 1  # Overall rank
                    })
        
        except Exception as e:
            print(f"Error processing {peak_dir}: {e}")
            continue
    
    if not all_connections:
        print("No valid connections found!")
        return None
    
    # Create DataFrame
    network_df = pd.DataFrame(all_connections)
    
    # Add additional metrics
    network_df['log_weight'] = np.log10(network_df['weight'] + 1e-10)  # Log scale for visualization
    network_df['normalized_weight'] = (network_df['weight'] - network_df['weight'].min()) / (network_df['weight'].max() - network_df['weight'].min())
    
    # Sort by weight (descending)
    network_df = network_df.sort_values('weight', ascending=False)
    
    # Add rank within each target peak
    network_df['rank_within_target'] = network_df.groupby('target')['weight'].rank(method='dense', ascending=False)
    
    # Save to CSV
    output_path = os.path.join(analysis_directory, output_filename)
    network_df.to_csv(output_path, index=False)
    
    print(f"\nComplete network data saved to: {output_path}")
    print(f"Total connections: {len(network_df)}")
    print(f"Unique source peaks: {network_df['source'].nunique()}")
    print(f"Unique target peaks: {network_df['target'].nunique()}")
    print(f"Weight range: {network_df['weight'].min():.6f} to {network_df['weight'].max():.6f}")
    
    # Print summary statistics
    print("\nTop 10 strongest connections:")
    print(network_df[['source', 'target', 'weight']].head(10).to_string(index=False))
    
    # Print connections per target peak
    connections_per_target = network_df.groupby('target').size().sort_values(ascending=False)
    print(f"\nConnections per target peak:")
    print(connections_per_target.to_string())
    
    return network_df

def create_filtered_networks(analysis_directory, percentile_thresholds=[50, 75, 90, 95]):
    """
    Create multiple network files with different importance thresholds based on percentiles.
    
    Parameters:
    -----------
    analysis_directory : str
        Path to the directory containing the LSTM analysis results
    percentile_thresholds : list
        List of percentiles to use as thresholds (default: [50, 75, 90, 95])
    """
    
    # First create the complete network to get weight distribution
    complete_network = create_complete_peak_network(analysis_directory, "complete_peak_network_data.csv")
    
    if complete_network is None:
        return
    
    # Create filtered networks based on percentiles
    for percentile in percentile_thresholds:
        threshold = np.percentile(complete_network['weight'], percentile)
        
        # Filter the network
        filtered_network = complete_network[complete_network['weight'] >= threshold].copy()
        
        # Reset rank within target
        filtered_network['rank_within_target'] = filtered_network.groupby('target')['weight'].rank(method='dense', ascending=False)
        
        # Save filtered network
        filename = f"network_top_{100-percentile}percent.csv"
        output_path = os.path.join(analysis_directory, filename)
        filtered_network.to_csv(output_path, index=False)
        
        print(f"\nTop {100-percentile}% network saved to: {filename}")
        print(f"Connections: {len(filtered_network)} (threshold: {threshold:.6f})")

def analyze_network_properties(network_df):
    """
    Analyze and print network properties.
    
    Parameters:
    -----------
    network_df : pd.DataFrame
        Network DataFrame from create_complete_peak_network
    """
    
    print("\n" + "="*60)
    print("NETWORK ANALYSIS")
    print("="*60)
    
    # Basic statistics
    print(f"Total edges: {len(network_df)}")
    print(f"Unique nodes: {len(set(network_df['source']) | set(network_df['target']))}")
    
    # In-degree and out-degree analysis
    in_degree = network_df.groupby('target').size().sort_values(ascending=False)
    out_degree = network_df.groupby('source').size().sort_values(ascending=False)
    
    print(f"\nHighest in-degree (most predicted peaks):")
    print(in_degree.head().to_string())
    
    print(f"\nHighest out-degree (most predictive peaks):")
    print(out_degree.head().to_string())
    
    # Weight distribution
    print(f"\nWeight statistics:")
    print(f"Mean: {network_df['weight'].mean():.6f}")
    print(f"Median: {network_df['weight'].median():.6f}")
    print(f"Std: {network_df['weight'].std():.6f}")
    print(f"Min: {network_df['weight'].min():.6f}")
    print(f"Max: {network_df['weight'].max():.6f}")

# Main execution function
def main():
    """
    Main function to run the complete peak network analysis.
    Modify the analysis_directory path as needed.
    """
    
    # Set your analysis directory path here
    analysis_directory = "/Users/danielsinausia/Documents/Paper Cations/LSTM/1-15_08"
    
    print("Creating complete peak network analysis...")
    print("="*60)
    
    # Create complete network
    complete_network = create_complete_peak_network(
        analysis_directory=analysis_directory,
        output_filename="complete_peak_network_data.csv",
        min_importance_threshold=0.0,  # Include all positive connections
        max_connections_per_peak=None  # No limit on connections per peak
    )
    
    if complete_network is not None:
        # Analyze network properties
        analyze_network_properties(complete_network)
        
        # Create filtered networks
        print("\n" + "="*60)
        print("CREATING FILTERED NETWORKS")
        print("="*60)
        
        create_filtered_networks(
            analysis_directory=analysis_directory,
            percentile_thresholds=[50, 75, 90, 95, 99]
        )
        
        print("\n" + "="*60)
        print("ANALYSIS COMPLETE!")
        print("="*60)
        print(f"All files saved in: {analysis_directory}")
        
    else:
        print("Failed to create network. Please check your directory path and files.")

if __name__ == "__main__":
    main()
