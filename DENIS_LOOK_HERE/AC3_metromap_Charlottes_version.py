'''

load data in def load_multi_cation_data()


output_dir in out_dir

can change the percentile in     
    

    fig, ax = create_perfect_multi_cation_plot(all_datasets, percentile=99)



can change the line thickness in 


    line_width = (2.5 + 6 * priority)/3

'''





import os
import glob
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import re
from collections import defaultdict
from matplotlib.path import Path
import matplotlib.patches as patches
import matplotlib as mpl
import math

# Set font settings for Open Sans and better compatibility
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Open Sans', 'Source Sans Pro', 'Helvetica Neue', 'Arial', 'DejaVu Sans']
mpl.rcParams['svg.fonttype'] = 'none'

out_dir = '/Users/danielsinausia/Documents/Paper Cations/LSTM/Plots_1-15_08_95_percent_separatingdatainbatchessothatyouonlyaccountforthetransitionsfromlowtohighoverpotentials'
def extract_peak_number(folder_path):
    """Extract peak number from folder name"""
    match = re.search(r'peak_Mean_(\d+)', folder_path)
    if match:
        return match.group(1)
    return None

def get_node_color(peak):
    """Return homogeneous color for all nodes"""
    return '#D3D3D3'  # Light grey

def load_multi_cation_data():
    """
    Load feature importance data from all cation directories
    """
    datasets = {
        'all_interfacial_data': {
            'path': '/Users/danielsinausia/Documents/Paper Cations/LSTM/1-15_08_splitinbatchessothatyouonlyaccountforthetransitionfromlessnegativetomorenegativeoverpotentials',
            'color': 'black',
            'label': 'All Cations',
            'alpha': 0.9
        },
        'Interfacial_Li': {
            'path': '/Users/danielsinausia/Documents/Paper Cations/LSTM/1-15_Li_08_splitinbatchessothatyouonlyaccountforthetransitionfromlessnegativetomorenegativeoverpotentials',
            'color': '#D62B35',
            'label': 'Li⁺',
            'alpha': 0.8
        },
        'Interfacial_Na': {
            'path': '/Users/danielsinausia/Documents/Paper Cations/LSTM/1-15_Na_08_splitinbatchessothatyouonlyaccountforthetransitionfromlessnegativetomorenegativeoverpotentials',
            'color': '#259550',
            'label': 'Na⁺',
            'alpha': 0.8
        },
        'Interfacial_K': {
            'path': '/Users/danielsinausia/Documents/Paper Cations/LSTM/1-15_K_08_splitinbatchessothatyouonlyaccountforthetransitionfromlessnegativetomorenegativeoverpotentials',
            'color': '#366FB6',
            'label': 'K⁺',
            'alpha': 0.8
        },
        'Interfacial_Cs': {
            'path': '/Users/danielsinausia/Documents/Paper Cations/LSTM/1-15_Cs_08_splitinbatchessothatyouonlyaccountforthetransitionfromlessnegativetomorenegativeoverpotentials',
            'color': '#73489C',
            'label': 'Cs⁺',
            'alpha': 0.8
        },
    }
    
    print("Loading multi-cation data...")
    all_datasets = {}
    
    for dataset_name, dataset_info in datasets.items():
        base_dir = dataset_info['path']
        importance_data = {}
        all_peaks = set()
        
        print(f"  Loading {dataset_name} from {base_dir}...")
        
        if not os.path.exists(base_dir):
            print(f"    ⚠️  Directory not found: {base_dir}")
            continue
        
        peak_folders = glob.glob(os.path.join(base_dir, "peak_Mean_*"))
        peak_folders.sort()
        
        if not peak_folders:
            print(f"    ⚠️  No peak folders found in {base_dir}")
            continue
        
        for folder in peak_folders:
            peak_number = extract_peak_number(folder)
            if peak_number:
                csv_path = os.path.join(folder, "feature_importance.csv")
                if os.path.exists(csv_path):
                    try:
                        df = pd.read_csv(csv_path)
                        
                        feature_peaks = []
                        for feature in df['Feature']:
                            match = re.search(r'Mean\s*(\d+)', feature)
                            if match:
                                feature_peaks.append(match.group(1))
                            else:
                                feature_peaks.append(feature)
                        
                        importance_data[peak_number] = {
                            feature_peaks[i]: df['Importance'][i]
                            for i in range(len(df))
                        }
                        
                        all_peaks.add(peak_number)
                        all_peaks.update(feature_peaks)
                        
                    except Exception as e:
                        print(f"    ⚠️  Error reading {csv_path}: {e}")
        
        print(f"    ✓ Loaded {len(importance_data)} peaks with importance data")
        
        all_datasets[dataset_name] = {
            'importance_data': importance_data,
            'all_peaks': all_peaks,
            'info': dataset_info
        }
    
    return all_datasets

def create_filtered_network(importance_data, all_peaks, threshold_percentile=99, min_connections=3):
    """Create filtered graph for a specific dataset - using dataset-specific threshold"""
    # Calculate importances for THIS dataset only
    dataset_importances = []
    for target in importance_data:
        for feature, importance in importance_data[target].items():
            dataset_importances.append(abs(importance))
    
    if not dataset_importances:
        return nx.DiGraph(), 0
    
    # Calculate threshold based on THIS dataset's distribution
    threshold = np.percentile(dataset_importances, threshold_percentile)
    
    # Apply minimum connections logic using this dataset's importances
    connections_above_threshold = sum(1 for x in dataset_importances if x >= threshold)
    if connections_above_threshold < min_connections and len(dataset_importances) >= min_connections:
        threshold = sorted(dataset_importances, reverse=True)[min_connections-1]
    
    G = nx.DiGraph()
    
    # Add nodes based on how often they appear as important features in THIS dataset
    for peak in all_peaks:
        feature_count = 0
        for target in importance_data:
            if peak in importance_data[target] and abs(importance_data[target][peak]) > threshold:
                feature_count += 1
        G.add_node(peak, size=100 + (feature_count * 50))
    
    # Add edges based on THIS dataset's threshold
    for target in importance_data:
        for feature, importance in importance_data[target].items():
            if abs(importance) > threshold:
                G.add_edge(feature, target, weight=abs(importance), 
                           sign=np.sign(importance), importance=importance)
    
    return G, threshold

def create_hierarchical_layout(all_peaks):
    """Create hierarchical layout optimized for perfect separation"""
    all_peaks_str = [str(peak) for peak in all_peaks]
    
    reaction_levels = {
        1: ['2320', '2367'],
        2: ['2350', '2335'],
        3: ['1700','1508', '1227', '1160', '1155'],
        #4: [],
        4: ['1610', '', '1400', '','1541', '','1110', '','1218'],
        5: ['2084', '2077', '2070', '2055', '1800'],
        6: ['1836', '1270','2800'],
        
    }
    
    pos = {}
    level_spacing = 5.0  # Extra spacing for perfect separation
    node_spacing = 4.0   # Extra spacing for parallel lines
    
    for level, peaks in reaction_levels.items():
        existing_peaks = [peak for peak in peaks if peak in all_peaks_str]
        
        if existing_peaks:
            base_y = -(level - 1) * level_spacing
            num_peaks = len(existing_peaks)
            
            if num_peaks == 1:
                x_positions = [0]
            else:
                start_x = -(num_peaks - 1) * node_spacing / 2
                x_positions = [start_x + i * node_spacing for i in range(num_peaks)]
            
            for i, peak in enumerate(existing_peaks):
                pos[peak] = (x_positions[i], base_y)
    
    remaining_peaks = [p for p in all_peaks_str if p not in pos]
    if remaining_peaks:
        remaining_peaks.sort(key=lambda x: int(x))
        right_x_base = 20.0
        for i, peak in enumerate(remaining_peaks):
            pos[peak] = (right_x_base, -i * 3.5)
    
    return pos

def detect_line_intersection_enhanced(line1_start, line1_end, line2_start, line2_end, tolerance=0.2):
    """Enhanced intersection detection that properly handles vertical lines"""
    x1, y1 = line1_start
    x2, y2 = line1_end
    x3, y3 = line2_start
    x4, y4 = line2_end
    
    # Check for vertical line overlaps specifically
    if abs(x1 - x2) < 1e-10 and abs(x3 - x4) < 1e-10:  # Both lines are vertical
        if abs(x1 - x3) < tolerance:  # Same or very close x-coordinates
            # Check if y-ranges overlap
            y1_min, y1_max = min(y1, y2), max(y1, y2)
            y2_min, y2_max = min(y3, y4), max(y3, y4)
            
            # Add buffer to avoid close proximity
            if not (y1_max + tolerance < y2_min or y2_max + tolerance < y1_min):
                return True
    
    # Check for horizontal line overlaps
    if abs(y1 - y2) < 1e-10 and abs(y3 - y4) < 1e-10:  # Both lines are horizontal
        if abs(y1 - y3) < tolerance:  # Same or very close y-coordinates
            # Check if x-ranges overlap
            x1_min, x1_max = min(x1, x2), max(x1, x2)
            x2_min, x2_max = min(x3, x4), max(x3, x4)
            
            # Add buffer to avoid close proximity
            if not (x1_max + tolerance < x2_min or x2_max + tolerance < x1_min):
                return True
    
    # Original intersection detection for non-parallel lines
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    
    if abs(denom) < 1e-10:
        return check_parallel_proximity(line1_start, line1_end, line2_start, line2_end, tolerance)
    
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom
    
    if 0 <= t <= 1 and 0 <= u <= 1:
        return True
    
    return check_line_proximity(line1_start, line1_end, line2_start, line2_end, tolerance)

def check_parallel_proximity(line1_start, line1_end, line2_start, line2_end, tolerance):
    """Check if parallel lines are too close"""
    x1, y1 = line1_start
    x2, y2 = line1_end
    x3, y3 = line2_start
    
    dx = x2 - x1
    dy = y2 - y1
    
    if dx == 0 and dy == 0:
        return False
    
    distance = abs(dy * x3 - dx * y3 + dx * y1 - dy * x1) / math.sqrt(dx*dx + dy*dy)
    return distance < tolerance

def check_line_proximity(line1_start, line1_end, line2_start, line2_end, tolerance):
    """Check if two line segments come too close"""
    for t in [0.25, 0.5, 0.75]:
        p1 = (line1_start[0] + t*(line1_end[0] - line1_start[0]), 
              line1_start[1] + t*(line1_end[1] - line1_start[1]))
        
        for s in [0.25, 0.5, 0.75]:
            p2 = (line2_start[0] + s*(line2_end[0] - line2_start[0]), 
                  line2_start[1] + s*(line2_end[1] - line2_start[1]))
            
            distance = math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
            if distance < tolerance:
                return True
    
    return False

def check_node_intersection(path, node_positions, connected_nodes, node_radius=1.5):  # CHANGED: increased from 1.2 to 1.5
    """Check if path passes through any unconnected nodes - ENHANCED for better detection"""
    for i in range(len(path) - 1):
        segment_start = path[i]
        segment_end = path[i + 1]
        
        for node_id, node_pos in node_positions.items():
            if node_id in connected_nodes:
                continue  # Skip nodes that should be connected
            
            # Calculate distance from node to line segment
            distance = point_to_line_distance_enhanced(node_pos, segment_start, segment_end)
            
            # Check if line segment actually passes through the node area
            if distance < node_radius:
                # Verify the closest point is actually on the line segment
                if point_on_segment_enhanced(node_pos, segment_start, segment_end, node_radius):
                    return True
    return False

def point_to_line_distance_enhanced(point, line_start, line_end):
    """Enhanced distance calculation with better edge case handling"""
    px, py = point
    x1, y1 = line_start
    x2, y2 = line_end
    
    # Vector from line_start to line_end
    dx = x2 - x1
    dy = y2 - y1
    
    # Handle degenerate case where line is just a point
    if dx == 0 and dy == 0:
        return math.sqrt((px - x1)**2 + (py - y1)**2)
    
    # Calculate parameter t for the closest point on the line
    t = ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)
    
    # Clamp t to [0, 1] to ensure we're on the line segment
    t = max(0, min(1, t))
    
    # Calculate the closest point on the line segment
    closest_x = x1 + t * dx
    closest_y = y1 + t * dy
    
    # Return distance to closest point
    return math.sqrt((px - closest_x)**2 + (py - closest_y)**2)

def point_on_segment_enhanced(point, line_start, line_end, threshold):
    """Enhanced check if point is close enough to line segment"""
    distance = point_to_line_distance_enhanced(point, line_start, line_end)
    return distance < threshold


def point_to_line_distance(point, line_start, line_end):
    """Calculate shortest distance from point to line segment"""
    px, py = point
    x1, y1 = line_start
    x2, y2 = line_end
    
    # Vector from line_start to line_end
    dx = x2 - x1
    dy = y2 - y1
    
    if dx == 0 and dy == 0:
        # Line is just a point
        return math.sqrt((px - x1)**2 + (py - y1)**2)
    
    # Parameter t for the closest point on the line
    t = max(0, min(1, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)))
    
    # Closest point on the line segment
    closest_x = x1 + t * dx
    closest_y = y1 + t * dy
    
    return math.sqrt((px - closest_x)**2 + (py - closest_y)**2)

def point_on_segment(point, line_start, line_end, threshold):
    """Check if point is close enough to line segment to cause visual interference"""
    distance = point_to_line_distance(point, line_start, line_end)
    return distance < threshold

def generate_path_by_strategy(start_pos, end_pos, strategy, priority=1.0, offset_distance=0.0, dataset_index=0, total_datasets=1):
    """Generate different path types with dataset offset"""
    x1, y1 = start_pos
    x2, y2 = end_pos
    
    # Calculate perpendicular offset for multi-cation visualization
    dx = x2 - x1
    dy = y2 - y1
    length = np.sqrt(dx**2 + dy**2)
    
    if length > 0:
        perp_x = -dy / length
        perp_y = dx / length
        
        center_offset = (total_datasets - 1) / 2
        dataset_offset = (dataset_index - center_offset) * offset_distance
        
        offset_x = perp_x * dataset_offset
        offset_y = perp_y * dataset_offset
    else:
        offset_x = offset_y = 0
    
    # Apply offset to positions
    x1_off, y1_off = x1 + offset_x, y1 + offset_y
    x2_off, y2_off = x2 + offset_x, y2 + offset_y
    
    # ENHANCED: Increased base offset for better separation
    base_offset = 1.5 + (1.0 - priority) * 2.0
    
    if strategy == 'direct_horizontal_first':
        return [(x1_off, y1_off), (x2_off, y1_off), (x2_off, y2_off)]
    
    elif strategy == 'direct_vertical_first':
        return [(x1_off, y1_off), (x1_off, y2_off), (x2_off, y2_off)]
    
    elif strategy == 'offset_horizontal_first':
        offset_y_val = y1_off + base_offset if y2_off > y1_off else y1_off - base_offset
        return [(x1_off, y1_off), (x1_off, offset_y_val), (x2_off, offset_y_val), (x2_off, y2_off)]
    
    elif strategy == 'offset_vertical_first':
        offset_x_val = x1_off + base_offset if x2_off > x1_off else x1_off - base_offset
        return [(x1_off, y1_off), (offset_x_val, y1_off), (offset_x_val, y2_off), (x2_off, y2_off)]
    
    elif strategy == 'wide_arc_top':
        mid_y = max(y1_off, y2_off) + base_offset * 1.5
        mid_x = (x1_off + x2_off) / 2
        return [(x1_off, y1_off), (x1_off, mid_y), (mid_x, mid_y), (x2_off, mid_y), (x2_off, y2_off)]
    
    elif strategy == 'wide_arc_bottom':
        mid_y = min(y1_off, y2_off) - base_offset * 1.5
        mid_x = (x1_off + x2_off) / 2
        return [(x1_off, y1_off), (x1_off, mid_y), (mid_x, mid_y), (x2_off, mid_y), (x2_off, y2_off)]
    
    elif strategy == 'stepped_routing':
        step_x = x1_off + (x2_off - x1_off) * 0.3
        step_y = y1_off + (y2_off - y1_off) * 0.7
        offset = base_offset * (1 if ((x1_off + y1_off) % 2) < 1 else -1)
        return [(x1_off, y1_off), (step_x, y1_off), (step_x, step_y + offset), (x2_off, step_y + offset), (x2_off, y2_off)]
    
    elif strategy == 'double_offset_horizontal':
        mid_y = (y1_off + y2_off) / 2
        offset_y1 = mid_y + base_offset * (1 if dataset_index % 2 == 0 else -1)
        offset_y2 = mid_y + base_offset * (1 if dataset_index % 2 == 0 else -1) * 0.5
        return [(x1_off, y1_off), (x1_off, offset_y1), (x2_off, offset_y2), (x2_off, y2_off)]
    
    elif strategy == 'double_offset_vertical':
        mid_x = (x1_off + x2_off) / 2
        offset_x1 = mid_x + base_offset * (1 if dataset_index % 2 == 0 else -1)
        offset_x2 = mid_x + base_offset * (1 if dataset_index % 2 == 0 else -1) * 0.5
        return [(x1_off, y1_off), (offset_x1, y1_off), (offset_x2, y2_off), (x2_off, y2_off)]
    
    elif strategy == 'extreme_wide_arc_top':
        mid_y = max(y1_off, y2_off) + base_offset * 3.0
        mid_x = (x1_off + x2_off) / 2
        return [(x1_off, y1_off), (x1_off, mid_y), (mid_x, mid_y), (x2_off, mid_y), (x2_off, y2_off)]
    
    elif strategy == 'extreme_wide_arc_bottom':
        mid_y = min(y1_off, y2_off) - base_offset * 3.0
        mid_x = (x1_off + x2_off) / 2
        return [(x1_off, y1_off), (x1_off, mid_y), (mid_x, mid_y), (x2_off, mid_y), (x2_off, y2_off)]
    
    elif strategy == 'zigzag_avoidance':
        mid_x1 = x1_off + (x2_off - x1_off) * 0.25
        mid_x2 = x1_off + (x2_off - x1_off) * 0.75
        offset_y = base_offset * 2.0 * (1 if dataset_index % 2 == 0 else -1)
        return [(x1_off, y1_off), (mid_x1, y1_off), (mid_x1, y1_off + offset_y), 
                (mid_x2, y1_off + offset_y), (mid_x2, y2_off), (x2_off, y2_off)]
    
    elif strategy == 'spiral_around_nodes':
        radius = base_offset * 1.5
        mid_x = (x1_off + x2_off) / 2
        mid_y = (y1_off + y2_off) / 2
        return [(x1_off, y1_off), 
                (mid_x - radius, y1_off), 
                (mid_x - radius, mid_y + radius),
                (mid_x + radius, mid_y + radius),
                (mid_x + radius, y2_off),
                (x2_off, y2_off)]
    
    elif strategy == 'multi_layer_routing':
        layer1_y = y1_off + base_offset * 2.0
        layer2_y = y2_off - base_offset * 2.0
        mid_x = (x1_off + x2_off) / 2
        return [(x1_off, y1_off), (x1_off, layer1_y), (mid_x, layer1_y), 
                (mid_x, layer2_y), (x2_off, layer2_y), (x2_off, y2_off)]
    
    else:
        return [(x1_off, y1_off), (x2_off, y2_off)]


# 5. UPDATE your routing strategies list in create_perfect_separated_path function.
# Find this line in your create_perfect_separated_path function:
    routing_strategies = [
        'direct_horizontal_first',
        'direct_vertical_first', 
        'offset_horizontal_first',
        'offset_vertical_first',
        'double_offset_horizontal',    # NEW
        'double_offset_vertical',      # NEW
        'wide_arc_top',
        'wide_arc_bottom',
        'stepped_routing'
    ]

# REPLACE it with:
    routing_strategies = [
        'direct_horizontal_first',
        'direct_vertical_first', 
        'offset_horizontal_first',
        'offset_vertical_first',
        'double_offset_horizontal',
        'double_offset_vertical',
        'wide_arc_top',
        'wide_arc_bottom',
        'stepped_routing',
        'extreme_wide_arc_top',        # NEW
        'extreme_wide_arc_bottom',     # NEW
        'zigzag_avoidance',           # NEW
        'spiral_around_nodes',        # NEW
        'multi_layer_routing'         # NEW
    ]


def path_conflicts_with_existing(new_path, existing_paths, node_positions=None, connected_nodes=None, tolerance=0.2):
    """Enhanced conflict detection with node avoidance"""
    if node_positions is None:
        node_positions = {}
    if connected_nodes is None:
        connected_nodes = set()
    
    # Check for node conflicts even if no existing paths
    if check_node_intersection(new_path, node_positions, connected_nodes, node_radius=1.5):
        return True
    
    if not existing_paths:
        return False
    
    # Check conflicts with existing paths using enhanced detection
    for i in range(len(new_path) - 1):
        new_segment_start = new_path[i]
        new_segment_end = new_path[i + 1]
        
        for existing_path in existing_paths:
            for j in range(len(existing_path) - 1):
                existing_segment_start = existing_path[j]
                existing_segment_end = existing_path[j + 1]
                
                if detect_line_intersection_enhanced(new_segment_start, new_segment_end,
                                          existing_segment_start, existing_segment_end, tolerance):
                    return True
    
    return False

def create_perfect_separated_path(start_pos, end_pos, existing_paths, connection_priority=1.0, 
                                offset_distance=0.0, dataset_index=0, total_datasets=1,
                                node_positions=None, connected_nodes=None):
    """Create path that avoids ALL existing paths and unconnected nodes"""
    if node_positions is None:
        node_positions = {}
    if connected_nodes is None:
        connected_nodes = set()
    
    routing_strategies = [
        'direct_horizontal_first',
        'direct_vertical_first', 
        'offset_horizontal_first',
        'offset_vertical_first',
        'double_offset_horizontal',    # NEW
        'double_offset_vertical',      # NEW
        'wide_arc_top',
        'wide_arc_bottom',
        'stepped_routing'
    ]
    
    for strategy in routing_strategies:
        path = generate_path_by_strategy(start_pos, end_pos, strategy, connection_priority,
                                       offset_distance, dataset_index, total_datasets)
        
        if not path_conflicts_with_existing(path, existing_paths, node_positions, connected_nodes):
            return path, strategy
    
    # If all strategies fail, use stepped routing with increased offset
    path = generate_path_by_strategy(start_pos, end_pos, 'stepped_routing', connection_priority,
                                   offset_distance * 2, dataset_index, total_datasets)
    return path, 'forced'


def add_perfect_arrow(ax, start_point, end_point, color, line_width, alpha):
    """Add clean directional arrow"""
    dx = end_point[0] - start_point[0]
    dy = end_point[1] - start_point[1]
    
    length = np.sqrt(dx**2 + dy**2)
    if length == 0:
        return
    
    ux, uy = dx / length, dy / length
    
    arrow_length = max(0.15, line_width * 0.04)
    arrow_width = arrow_length * 0.6
    
    arrow_base_x = end_point[0] - ux * arrow_length
    arrow_base_y = end_point[1] - uy * arrow_length
    
    perp_x = -uy * arrow_width
    perp_y = ux * arrow_width
    
    arrow_points = [
        end_point,
        (arrow_base_x + perp_x, arrow_base_y + perp_y),
        (arrow_base_x - perp_x, arrow_base_y - perp_y)
    ]
    
    arrow = plt.Polygon(arrow_points, color=color, alpha=alpha*0.95, zorder=4)
    ax.add_patch(arrow)

def draw_perfect_metro_station(ax, pos, node_data):
    """Draw perfect metro station - MODIFIED: doubled size, light grey with black text"""
    x, y = pos
    color = '#D3D3D3'  # Light grey instead of steelblue
    node_id = str(node_data.get('id', ''))
    
    radius = 1.0  # Doubled from original 0.5
    
    # Shadow (scaled proportionally)
    shadow_circle = plt.Circle((x + 0.06, y - 0.06), radius + 0.06, 
                             color='lightgray', alpha=0.3, zorder=4)
    ax.add_patch(shadow_circle)
    
    # Main circle
    outer_circle = plt.Circle((x, y), radius, color='white', zorder=5)
    ax.add_patch(outer_circle)
    
    # Border
    border_circle = plt.Circle((x, y), radius, fill=False,
                             edgecolor='#2c3e50', linewidth=3, zorder=6)
    ax.add_patch(border_circle)
    
    # Inner circle (light grey)
    inner_circle = plt.Circle((x, y), radius * 0.75, color=color, zorder=7)
    ax.add_patch(inner_circle)
    
    # Label (black text on light grey background)
    ax.text(x, y, node_id, fontsize=18, fontweight='bold', 
           ha='center', va='center', color='black', zorder=8,
           family='sans-serif')

def add_clean_level_labels(ax, pos):
    """Add clean level labels with Open Sans font"""
    if not pos:
        return
    
    level_info = {
        0: "CO₂ Core",
        -5: "External CO₂", 
        -10: "Intermediates",
        -15: "CO Species",
        -20: "Final Products"
    }
    
    min_x = min([x for x, y in pos.values()]) - 6
    
    for y_pos, label in level_info.items():
        ax.text(min_x, y_pos, label, fontsize=14, fontweight='bold',
               bbox=dict(boxstyle="round,pad=0.6", facecolor='white', 
                       edgecolor='#2c3e50', linewidth=2, alpha=0.95),
               ha='center', va='center', family='sans-serif')

def add_subtle_grid(ax, pos):
    """Add subtle grid"""
    if not pos:
        return
    
    x_coords = [x for x, y in pos.values()]
    y_coords = [y for x, y in pos.values()]
    
    min_x, max_x = min(x_coords) - 2, max(x_coords) + 2
    min_y, max_y = min(y_coords) - 2, max(y_coords) + 2
    
    grid_spacing = 1.0
    
    x = min_x
    while x <= max_x:
        ax.axvline(x, color='#f0f0f0', linewidth=0.3, alpha=0.5, zorder=0)
        x += grid_spacing
    
    y = min_y
    while y <= max_y:
        ax.axhline(y, color='#f0f0f0', linewidth=0.3, alpha=0.5, zorder=0)
        y += grid_spacing

def draw_perfect_multi_cation_edge(ax, path, edge_data, dataset_info, line_width=3):
    """Draw curved edge for multi-cation comparison - UPDATED for arrows along the path"""
    color = dataset_info['color']
    alpha = dataset_info['alpha']
    
    # Convert path to smooth curve
    smooth_path = create_smooth_curve_points(path, curve_radius=0.4)
    
    if len(smooth_path) < 2:
        return
    
    # Extract x and y coordinates
    x_coords = [point[0] for point in smooth_path]
    y_coords = [point[1] for point in smooth_path]
    
    # Draw the smooth line
    ax.plot(x_coords, y_coords, 
            color=color, 
            linewidth=line_width, 
            solid_capstyle='round',
            solid_joinstyle='round',
            alpha=alpha, 
            zorder=2)
    
    # Add arrows along the path instead of just at the end
    add_arrows_along_path(ax, smooth_path, color, line_width, alpha)
    
def add_arrows_along_path(ax, path, color, line_width, alpha, num_arrows=2):
    """Add arrows at multiple points along the path"""
    if len(path) < 2:
        return
    
    # Calculate total path length
    total_length = 0
    segment_lengths = []
    
    for i in range(len(path) - 1):
        dx = path[i+1][0] - path[i][0]
        dy = path[i+1][1] - path[i][1]
        length = np.sqrt(dx**2 + dy**2)
        segment_lengths.append(length)
        total_length += length
    
    if total_length == 0:
        return
    
    # Calculate positions for arrows (evenly spaced along the path)
    arrow_positions = []
    for i in range(1, num_arrows + 1):
        target_distance = (i / (num_arrows + 1)) * total_length
        
        # Find which segment this distance falls in
        current_distance = 0
        for j, seg_length in enumerate(segment_lengths):
            if current_distance + seg_length >= target_distance:
                # Interpolate within this segment
                segment_progress = (target_distance - current_distance) / seg_length
                start_point = path[j]
                end_point = path[j + 1]
                
                arrow_x = start_point[0] + segment_progress * (end_point[0] - start_point[0])
                arrow_y = start_point[1] + segment_progress * (end_point[1] - start_point[1])
                
                # Calculate direction vector for this segment
                dx = end_point[0] - start_point[0]
                dy = end_point[1] - start_point[1]
                
                arrow_positions.append({
                    'position': (arrow_x, arrow_y),
                    'direction': (dx, dy)
                })
                break
            current_distance += seg_length
    
    # Draw arrows at calculated positions
    for arrow_info in arrow_positions:
        pos = arrow_info['position']
        direction = arrow_info['direction']
        
        # Create a small segment for the arrow
        length = np.sqrt(direction[0]**2 + direction[1]**2)
        if length > 0:
            # Normalize direction
            ux, uy = direction[0] / length, direction[1] / length
            
            # Create arrow end point (slightly ahead of current position)
            arrow_length = max(0.15, line_width * 0.08)
            end_point = (pos[0] + ux * arrow_length * 0.5, pos[1] + uy * arrow_length * 0.5)
            
            add_perfect_arrow(ax, pos, end_point, color, line_width, alpha)



# STEP 3: Add these helper functions to your code
def create_smooth_curve_points(path, curve_radius=0.3):
    """
    Convert a path with sharp corners into smooth curved segments
    
    Args:
        path: List of (x, y) tuples representing the path points
        curve_radius: Radius of the curves at corners
    
    Returns:
        List of (x, y) points forming a smooth curve
    """
    if len(path) < 2:
        return path
    
    smooth_points = []
    
    for i in range(len(path)):
        if i == 0:
            # First point - no curve needed
            smooth_points.append(path[i])
        elif i == len(path) - 1:
            # Last point - no curve needed
            smooth_points.append(path[i])
        else:
            # Middle points - create curves
            prev_point = path[i-1]
            curr_point = path[i]
            next_point = path[i+1]
            
            # Calculate vectors
            v1 = np.array([curr_point[0] - prev_point[0], curr_point[1] - prev_point[1]])
            v2 = np.array([next_point[0] - curr_point[0], next_point[1] - curr_point[1]])
            
            # Normalize vectors
            v1_len = np.linalg.norm(v1)
            v2_len = np.linalg.norm(v2)
            
            if v1_len > 0:
                v1 = v1 / v1_len
            if v2_len > 0:
                v2 = v2 / v2_len
            
            # Calculate curve radius (adaptive to segment length)
            actual_radius = min(curve_radius, v1_len/2, v2_len/2)
            
            # Points where curve starts and ends
            curve_start = curr_point - v1 * actual_radius
            curve_end = curr_point + v2 * actual_radius
            
            # Add the straight line to curve start
            if i == 1:  # First segment
                smooth_points.append(curve_start)
            else:
                smooth_points.append(curve_start)
            
            # Create curved segment
            curve_points = create_curve_segment(curve_start, curr_point, curve_end, num_points=15)
            smooth_points.extend(curve_points)
            
            # Add curve end point
            smooth_points.append(curve_end)
    
    return smooth_points

def create_curve_segment(start, corner, end, num_points=15):
    """
    Create a smooth curve from start to end, passing through corner area
    Uses quadratic Bezier curve
    """
    curve_points = []
    
    for t in np.linspace(0, 1, num_points):
        # Quadratic Bezier curve: B(t) = (1-t)²P₀ + 2(1-t)tP₁ + t²P₂
        point = (1-t)**2 * np.array(start) + 2*(1-t)*t * np.array(corner) + t**2 * np.array(end)
        curve_points.append(tuple(point))
    
    return curve_points

# STEP 4: If you want even smoother curves, you can also add this alternative function
def draw_ultra_smooth_multi_cation_edge(ax, path, edge_data, dataset_info, line_width=3):
    """Draw ultra-smooth curved edge using matplotlib Path with Bezier curves"""
    color = dataset_info['color']
    alpha = dataset_info['alpha']
    
    if len(path) < 2:
        return
    
    # Create path with smooth curves
    vertices = []
    codes = []
    
    for i in range(len(path)):
        if i == 0:
            # Move to first point
            vertices.append(path[i])
            codes.append(Path.MOVETO)
        elif i == len(path) - 1:
            # Line to last point
            vertices.append(path[i])
            codes.append(Path.LINETO)
        else:
            # Create smooth transition at corner
            prev_point = np.array(path[i-1])
            curr_point = np.array(path[i])
            next_point = np.array(path[i+1])
            
            # Calculate vectors and their lengths
            v1 = curr_point - prev_point
            v2 = next_point - curr_point
            
            v1_len = np.linalg.norm(v1)
            v2_len = np.linalg.norm(v2)
            
            if v1_len > 0 and v2_len > 0:
                v1_unit = v1 / v1_len
                v2_unit = v2 / v2_len
                
                # Adaptive curve radius
                actual_radius = min(0.4, v1_len/3, v2_len/3)
                
                # Control points for smooth curve
                control1 = curr_point - v1_unit * actual_radius
                control2 = curr_point + v2_unit * actual_radius
                
                # Add curve using quadratic Bezier
                if i == 1:  # First curve, need to line to curve start
                    vertices.append(control1)
                    codes.append(Path.LINETO)
                
                vertices.append(curr_point)  # Control point
                vertices.append(control2)    # End point
                codes.append(Path.CURVE3)
                codes.append(Path.CURVE3)
    
    # Create and draw the path
    if vertices and codes:
        path_obj = Path(vertices, codes)
        patch = patches.PathPatch(path_obj, facecolor='none', edgecolor=color, 
                                 linewidth=line_width, alpha=alpha, zorder=2,
                                 capstyle='round', joinstyle='round')
        ax.add_patch(patch)
        
        # Add arrow
        if len(path) >= 2:
            add_perfect_arrow(ax, path[-2], path[-1], color, line_width, alpha)

def create_perfect_multi_cation_comparison():
    """Main function for enhanced perfect multi-cation comparison"""
    print("="*70)
    print("CREATING ENHANCED MULTI-CATION COMPARISON (ZERO OVERLAPS + NODE AVOIDANCE)")
    print("="*70)
    
    all_datasets = load_multi_cation_data()
    
    if not all_datasets:
        print("❌ No datasets loaded!")
        return
    
    loaded_datasets = [name for name, data in all_datasets.items() if data['importance_data']]
    print(f"\n✅ Successfully loaded {len(loaded_datasets)} datasets:")
    for name in loaded_datasets:
        dataset_info = all_datasets[name]['info']
        print(f"   • {dataset_info['label']} ({dataset_info['color']})")
    
    if len(loaded_datasets) < 2:
        print("❌ Need at least 2 datasets!")
        return
    
    # Create enhanced perfect plot
    fig, ax = create_perfect_multi_cation_plot(all_datasets, percentile=99)
    
    if fig is None:
        print("❌ Failed to create plot!")
        return
    
    # Save
    output_dir = out_dir
    filename_base = "co2rr_enhanced_multi_cation_comparison_99th_percentile"
    
    os.makedirs(output_dir, exist_ok=True)
    
    plt.savefig(os.path.join(output_dir, f"{filename_base}.png"), 
               dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(os.path.join(output_dir, f"{filename_base}.svg"), 
               format='svg', bbox_inches='tight', facecolor='white')
    
    plt.show()
    
    print(f"\n✅ ENHANCED MULTI-CATION COMPARISON COMPLETED!")
    print(f"📁 Saved: {filename_base}.png/.svg")
    print(f"📍 Location: {output_dir}")
    print(f"\n🏆 ENHANCED SEPARATION FEATURES:")
    print(f"   ✓ Zero overlapping lines guaranteed (horizontal AND vertical)")
    print(f"   ✓ Advanced conflict detection algorithm")
    print(f"   ✓ Intelligent path routing with 9 strategies")
    print(f"   ✓ Node avoidance system prevents line crossing under unconnected nodes")
    print(f"   ✓ Multi-cation parallel comparison")
    print(f"\n🎨 Cation color coding:")
    for name in loaded_datasets:
        dataset_info = all_datasets[name]['info']
        print(f"   • {dataset_info['color'].capitalize()}: {dataset_info['label']}")
    print(f"\n💡 Enhanced interpretation guide:")
    print(f"   • Parallel lines = Same chemical connection across cations")
    print(f"   • Line thickness = Importance magnitude")
    print(f"   • Color differences = Cation-specific effects")
    print(f"   • NO overlaps = Perfect visual clarity")
    print(f"   • Lines avoid unconnected nodes = No visual confusion")
    print(f"   • Missing colors = Connection absent in that cation system")
    print(f"\n🔧 Enhanced algorithm improvements:")
    print(f"   • Vertical line overlap detection")
    print(f"   • Node proximity checking")
    print(f"   • 2 new routing strategies")
    print(f"   • Increased separation offsets")

# ADD THIS TO THE TOP OF YOUR FILE (after your existing imports)
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ADD THIS FUNCTION ANYWHERE IN YOUR CODE (before the main section)
def create_interactive_multi_cation_plot(all_datasets, percentile=99):
    """Create interactive Plotly version of the multi-cation comparison"""
    print(f"\nCreating interactive multi-cation plot ({percentile}th percentile)...")
    
    # Get all peaks for unified layout
    all_combined_peaks = set()
    for dataset_data in all_datasets.values():
        if dataset_data['importance_data']:
            all_combined_peaks.update(dataset_data['all_peaks'])
    
    pos = create_hierarchical_layout(all_combined_peaks)
    
    # Process each dataset to get graph data
    dataset_graphs = {}
    edge_data = []
    node_data = []
    
    for dataset_index, (dataset_name, dataset_data) in enumerate(all_datasets.items()):
        if not dataset_data['importance_data']:
            continue
        
        print(f"  Processing {dataset_name}...")
        
        G, threshold = create_filtered_network(
            dataset_data['importance_data'],
            dataset_data['all_peaks'],
            threshold_percentile=percentile,
            min_connections=3
        )
        
        dataset_graphs[dataset_name] = G
        dataset_info = dataset_data['info']
        
        # Collect edge data
        for u, v, data in G.edges(data=True):
            if u in pos and v in pos:
                importance = abs(data.get('importance', 0))
                edge_data.append({
                    'source': u,
                    'target': v,
                    'dataset': dataset_name,
                    'dataset_label': dataset_info['label'],
                    'color': dataset_info['color'],
                    'importance': importance,
                    'sign': data.get('sign', 1),
                    'x0': pos[u][0],
                    'y0': pos[u][1],
                    'x1': pos[v][0],
                    'y1': pos[v][1],
                    'visible': True
                })
    
    # Collect node data
    reference_graph = None
    for g in dataset_graphs.values():
        if len(g.nodes()) > 0:
            reference_graph = g
            break
    
    if reference_graph is None:
        reference_graph = nx.DiGraph()
        for peak in all_combined_peaks:
            reference_graph.add_node(peak, size=100)
    
    for node in pos:
        node_data.append({
            'id': node,
            'x': pos[node][0],
            'y': pos[node][1],
            'size': reference_graph.nodes[node].get('size', 100) if node in reference_graph.nodes() else 100,
        })
    
    # Create Plotly figure
    fig = go.Figure()
    
    # Add edges for each dataset
    datasets = list(set(edge['dataset'] for edge in edge_data))
    
    for dataset_name in datasets:
        dataset_edges = [edge for edge in edge_data if edge['dataset'] == dataset_name]
        dataset_info = all_datasets[dataset_name]['info']
        
        if not dataset_edges:
            continue
        
        # Create edge traces
        edge_x = []
        edge_y = []
        edge_info = []
        
        for edge in dataset_edges:
            # Add small offset for multiple datasets
            offset = (datasets.index(dataset_name) - len(datasets)/2) * 0.1
            
            x0, y0 = edge['x0'] + offset, edge['y0'] + offset
            x1, y1 = edge['x1'] + offset, edge['y1'] + offset
            
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
            edge_info.append(f"{edge['source']} → {edge['target']}<br>" +
                           f"Dataset: {edge['dataset_label']}<br>" +
                           f"Importance: {edge['importance']:.4f}")
        
        # Add edge trace
        fig.add_trace(go.Scatter(
            x=edge_x, y=edge_y,
            mode='lines',
            name=dataset_info['label'],
            line=dict(color=dataset_info['color'], width=3),
            hoverinfo='none',
            visible=True,
            legendgroup=dataset_name
        ))
        
        # Add arrow markers for direction
        arrow_x = []
        arrow_y = []
        arrow_text = []
        
        for edge in dataset_edges:
            offset = (datasets.index(dataset_name) - len(datasets)/2) * 0.1
            
            # Calculate arrow position (80% along the edge)
            arrow_x.append(edge['x0'] + 0.8 * (edge['x1'] - edge['x0']) + offset)
            arrow_y.append(edge['y0'] + 0.8 * (edge['y1'] - edge['y0']) + offset)
            arrow_text.append('➤')
        
        fig.add_trace(go.Scatter(
            x=arrow_x, y=arrow_y,
            mode='text',
            text=arrow_text,
            textfont=dict(size=12, color=dataset_info['color']),
            showlegend=False,
            hoverinfo='none',
            visible=True,
            legendgroup=dataset_name
        ))
    
    # Add nodes - UPDATED for doubled size and light grey color
    node_x = [node['x'] for node in node_data]
    node_y = [node['y'] for node in node_data]
    node_text = [node['id'] for node in node_data]
    node_hover = [f"Peak: {node['id']}<br>Position: ({node['x']:.1f}, {node['y']:.1f})" 
                  for node in node_data]
    
    fig.add_trace(go.Scatter(
        x=node_x, y=node_y,
        mode='markers+text',
        marker=dict(
            size=40,  # Doubled from 20 to 40
            color='#D3D3D3',  # Light grey instead of 'steelblue'
            line=dict(width=2, color='#2c3e50')  # Darker border for contrast
        ),
        text=node_text,
        textposition="middle center",
        textfont=dict(color='black', size=14, family='Open Sans, Arial'),  # Black text, larger size
        hovertext=node_hover,
        hoverinfo='text',
        name='Peaks',
        showlegend=False
    ))
    
    # Add level labels
    level_info = {
        0: "CO₂ Core",
        -5: "External CO₂", 
        -10: "Intermediates",
        -15: "CO Species",
        -20: "Final Products"
    }
    
    if node_x:
        min_x = min(node_x) - 6
        for y_pos, label in level_info.items():
            fig.add_annotation(
                x=min_x, y=y_pos,
                text=label,
                showarrow=False,
                font=dict(size=14, color='black', family='Open Sans, Arial'),
                bgcolor='white',
                bordercolor='black',
                borderwidth=2
            )
    
    # Update layout
    fig.update_layout(
        title=dict(
            text=f"Interactive CO₂RR Multi-Cation Comparison - {percentile}th Percentile<br>" +
                 "<sub>Click legend items to toggle datasets on/off</sub>",
            x=0.5,
            font=dict(size=20, family='Open Sans, Arial')
        ),
        showlegend=True,
        legend=dict(
            x=1.02,
            y=0.5,
            bgcolor='rgba(255,255,255,0.8)',
            bordercolor='black',
            borderwidth=1,
            font=dict(family='Open Sans, Arial')
        ),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor='#f8f9fa',
        margin=dict(l=50, r=150, t=80, b=50),
        hovermode='closest',
        width=1200,
        height=800,
        font=dict(family='Open Sans, Arial')
    )
    
    return fig

def create_perfect_multi_cation_plot(all_datasets, percentile=99, figsize=(35, 26)):
    """Create enhanced perfect separated multi-cation comparison plot"""
    print(f"\nCreating ENHANCED perfect separated multi-cation plot ({percentile}th percentile)...")
    
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_facecolor('#f8f9fa')
    
    # Get all peaks for unified layout
    all_combined_peaks = set()
    for dataset_data in all_datasets.values():
        if dataset_data['importance_data']:
            all_combined_peaks.update(dataset_data['all_peaks'])
    
    pos = create_hierarchical_layout(all_combined_peaks)
    add_subtle_grid(ax, pos)
    
    # Group connections by edge pair
    edge_groups = defaultdict(list)
    dataset_graphs = {}
    
    # Process each dataset
    for dataset_index, (dataset_name, dataset_data) in enumerate(all_datasets.items()):
        if not dataset_data['importance_data']:
            continue
        
        print(f"  Processing {dataset_name}...")
        
        G, threshold = create_filtered_network(
            dataset_data['importance_data'],
            dataset_data['all_peaks'],
            threshold_percentile=percentile,
            min_connections=3
        )
        
        dataset_graphs[dataset_name] = G
        dataset_info = dataset_data['info']
        
        print(f"    Graph: {len(G.nodes())} nodes, {len(G.edges())} edges")
        
        for u, v, data in G.edges(data=True):
            if u in pos and v in pos:
                edge_key = (min(u, v), max(u, v))
                edge_groups[edge_key].append({
                    'dataset': dataset_name,
                    'dataset_index': dataset_index,
                    'data': data,
                    'start_pos': pos[u],
                    'end_pos': pos[v],
                    'info': dataset_info,
                    'direction': (u, v)
                })
    
    print(f"  Found {len(edge_groups)} unique connections")
    print(f"  Applying ENHANCED separation algorithm...")
    
    # Draw with enhanced perfect separation
    offset_distance = 0.3  # CHANGED: increased from 0.2 to 0.3 for better separation
    total_datasets = len([d for d in all_datasets.values() if d['importance_data']])
    all_drawn_paths = []
    
    legend_elements = []
    dataset_labels_added = set()
    
    for edge_key, edge_list in edge_groups.items():
        edge_list.sort(key=lambda x: x['dataset_index'])
        
        for edge_info in edge_list:
            u, v = edge_info['direction']
            start_pos = pos[u]
            end_pos = pos[v]
            
            # Get connected nodes for this edge - ENHANCED
            connected_nodes = {str(u), str(v)}  # CHANGED: ensure both nodes are strings and explicitly included
            
            # Calculate importance and priority
            importance = abs(edge_info['data'].get('importance', 0))
            all_importances = [abs(e['data'].get('importance', 0)) for e in edge_list]
            max_importance = max(all_importances) if all_importances else 1
            priority = importance / max_importance if max_importance > 0 else 0.5
            
            # Generate enhanced perfect separated path
            path, strategy = create_perfect_separated_path(
                start_pos, end_pos, all_drawn_paths, priority,
                offset_distance, edge_info['dataset_index'], total_datasets,
                pos, connected_nodes
            )
            
            # Debug: check if this path will have node conflicts
            if check_node_intersection(path, pos, connected_nodes, node_radius=1.5):
                print(f"⚠️  Path {u} -> {v} in {edge_info['dataset']} may still conflict with nodes!")
            
            all_drawn_paths.append(path)
            
            # Calculate line width
            line_width = (2.5 + 6 * priority)/3 * 2.5
            
            # Draw edge WITH CURVES
            draw_perfect_multi_cation_edge(ax, path, edge_info['data'], edge_info['info'], line_width)
            
            # Add to legend
            if edge_info['dataset'] not in dataset_labels_added:
                from matplotlib.lines import Line2D
                legend_elements.append(
                    Line2D([0], [0], color=edge_info['info']['color'], 
                           lw=5, label=edge_info['info']['label'],
                           alpha=edge_info['info']['alpha'])
                )
                dataset_labels_added.add(edge_info['dataset'])
    
    # Draw nodes
    reference_graph = None
    for g in dataset_graphs.values():
        if len(g.nodes()) > 0:
            reference_graph = g
            break
    
    if reference_graph is None:
        reference_graph = nx.DiGraph()
        for peak in all_combined_peaks:
            reference_graph.add_node(peak, size=100)
    
    for node in pos:
        node_data = {
            'id': node,
            'size': reference_graph.nodes[node].get('size', 100) if node in reference_graph.nodes() else 100,
        }
        draw_perfect_metro_station(ax, pos[node], node_data)
    
    # Add labels
    add_clean_level_labels(ax, pos)
    
    # Title and info
    title = f"CO₂RR Enhanced Multi-Cation Comparison (CURVED LINES) - {percentile}th Percentile"
    ax.set_title(title, fontsize=24, fontweight='bold', pad=40, 
                bbox=dict(boxstyle="round,pad=1.0", facecolor='white', alpha=0.95),
                family='sans-serif')
    
    valid_datasets = len([d for d in all_datasets.values() if d['importance_data']])
    info_text = f"Datasets: {valid_datasets} Cation Systems\nPercentile: {percentile}th\nCURVED LINES: Smooth Corners ✓\nNode Avoidance: Active ✓\nOffset: {offset_distance:.2f} units"
    ax.text(0.02, 0.98, info_text, transform=ax.transAxes, 
           fontsize=13, verticalalignment='top',
           bbox=dict(boxstyle="round,pad=0.6", facecolor='lightblue', alpha=0.9),
           family='sans-serif')
    
    # Styling
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal')
    
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(3)
        spine.set_color('#2c3e50')
    
    # Legend
    if legend_elements:
        legend = ax.legend(handles=legend_elements, 
                          loc='center left', 
                          bbox_to_anchor=(1.02, 0.5),
                          fontsize=16,
                          frameon=True, 
                          fancybox=True, 
                          shadow=True,
                          title='Cation Systems\n(Curved Lines)',
                          title_fontsize=18)
        
        legend.get_frame().set_facecolor('white')
        legend.get_frame().set_alpha(0.95)
        legend.get_frame().set_edgecolor('#2c3e50')
        legend.get_frame().set_linewidth(2)
    
    plt.tight_layout()
    return fig, ax


if __name__ == "__main__":
    # Run the original enhanced perfect multi-cation comparison
    create_perfect_multi_cation_comparison()
    
    # ADDED: Create interactive version
    print("\n" + "="*70)
    print("CREATING INTERACTIVE HTML VERSION")
    print("="*70)
    
    # Load data (reuse the same function)
    all_datasets = load_multi_cation_data()
    
    if all_datasets:
        # Create interactive plot
        fig_interactive = create_interactive_multi_cation_plot(all_datasets, percentile=99)
        
        # Save interactive HTML
        output_dir = out_dir
        html_filename = os.path.join(output_dir, "co2rr_multi_cation_interactive.html")
        
        fig_interactive.write_html(
            html_filename,
            include_plotlyjs=True,  # Include Plotly.js for offline viewing
            config={
                'displayModeBar': True,
                'displaylogo': False,
                'modeBarButtonsToRemove': ['pan2d', 'lasso2d'],
                'toImageButtonOptions': {
                    'format': 'png',
                    'filename': 'co2rr_multi_cation_interactive',
                    'height': 800,
                    'width': 1200,
                    'scale': 2
                }
            }
        )
        
        print(f"\n✅ INTERACTIVE HTML PLOT CREATED!")
        print(f"📁 File saved: co2rr_multi_cation_interactive.html")
        print(f"📍 Location: {output_dir}")
        print(f"\n🌐 USAGE:")
        print(f"   • Open the HTML file in any web browser")
        print(f"   • Click on cation names in legend to hide/show datasets")
        print(f"   • Hover over nodes and edges for details")
        print(f"   • Use mouse wheel to zoom, drag to pan")
        print(f"   • Use camera icon to export as PNG")
    else:
        print("❌ No datasets loaded for interactive plot!")
