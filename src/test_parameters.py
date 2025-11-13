"""
Script to test different parameter values and compare them against the current solution.

This script:
1. Loads the observed data
2. Tests user-specified parameters
3. Compares against the current solution from solution.txt
4. Computes fit quality metrics for both sets of parameters
5. Visualizes the comparison
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
import os


def parametric_curve(t, theta, M, X):
    """Calculate (x, y) for given t and parameters"""
    x = t * np.cos(theta) - np.exp(M * np.abs(t)) * np.sin(0.3 * t) * np.sin(theta) + X
    y = 42 + t * np.sin(theta) + np.exp(M * np.abs(t)) * np.sin(0.3 * t) * np.cos(theta)
    return x, y


def generate_curve_points(theta, M, X, t_values):
    """Generate curve points for given parameters and t values"""
    x_vals, y_vals = parametric_curve(t_values, theta, M, X)
    return np.column_stack([x_vals, y_vals])


def compute_mse_objective(theta, M, X, observed_points):
    """
    Compute MSE objective: mean squared distance from observed points to curve
    """
    # Sample t values densely (1000 points between 6 and 60)
    t_sample = np.linspace(6, 60, 1000)
    predicted_points = generate_curve_points(theta, M, X, t_sample)
    
    # For each observed point, find the closest predicted point
    distances = cdist(observed_points, predicted_points, metric='euclidean')
    min_distances = distances.min(axis=1)
    
    # Return mean squared distance
    return np.mean(min_distances**2)


def compute_l1_distance(theta, M, X, observed_points, n_uniform_samples=100):
    """
    Compute L1 distance between uniformly sampled points
    This is the assessment metric
    """
    # Generate uniform samples on the predicted curve
    t_uniform = np.linspace(6, 60, n_uniform_samples)
    predicted_uniform = generate_curve_points(theta, M, X, t_uniform)
    
    # For each predicted point, find closest observed point
    distances = cdist(predicted_uniform, observed_points, metric='cityblock')
    min_distances = distances.min(axis=1)
    
    return np.mean(min_distances)


def compute_rmse(theta, M, X, observed_points):
    """
    Compute Root Mean Squared Error
    """
    t_sample = np.linspace(6, 60, 1000)
    predicted_points = generate_curve_points(theta, M, X, t_sample)
    
    distances = cdist(observed_points, predicted_points, metric='euclidean')
    min_distances = distances.min(axis=1)
    
    return np.sqrt(np.mean(min_distances**2))


def compute_max_distance(theta, M, X, observed_points):
    """
    Compute maximum distance from observed points to curve
    """
    t_sample = np.linspace(6, 60, 1000)
    predicted_points = generate_curve_points(theta, M, X, t_sample)
    
    distances = cdist(observed_points, predicted_points, metric='euclidean')
    min_distances = distances.min(axis=1)
    
    return np.max(min_distances)


def evaluate_parameters(theta, M, X, observed_points, label="Parameters"):
    """
    Evaluate a set of parameters against observed data
    Returns dictionary of metrics
    """
    mse_obj = compute_mse_objective(theta, M, X, observed_points)
    l1_dist = compute_l1_distance(theta, M, X, observed_points, n_uniform_samples=100)
    rmse = compute_rmse(theta, M, X, observed_points)
    max_dist = compute_max_distance(theta, M, X, observed_points)
    
    return {
        'label': label,
        'theta_rad': theta,
        'theta_deg': np.rad2deg(theta),
        'M': M,
        'X': X,
        'mse_objective': mse_obj,
        'l1_distance': l1_dist,
        'rmse': rmse,
        'max_distance': max_dist
    }


def print_comparison(results_list):
    """
    Print comparison table of multiple parameter sets
    """
    print("\n" + "="*100)
    print("PARAMETER COMPARISON AND FIT QUALITY METRICS")
    print("="*100)
    
    for i, result in enumerate(results_list):
        print(f"\n{i+1}. {result['label']}")
        print("-" * 100)
        print(f"   Parameters:")
        print(f"     θ = {result['theta_deg']:.6f} degrees  ({result['theta_rad']:.6f} radians)")
        print(f"     M = {result['M']:.6f}")
        print(f"     X = {result['X']:.6f}")
        print(f"\n   Fit Quality Metrics:")
        print(f"     MSE Objective:          {result['mse_objective']:.6f}")
        print(f"     L1 Distance (assess):   {result['l1_distance']:.6f}")
        print(f"     RMSE:                   {result['rmse']:.6f}")
        print(f"     Max Distance:           {result['max_distance']:.6f}")
    
    # Print relative comparison
    if len(results_list) >= 2:
        print("\n" + "="*100)
        print("RELATIVE COMPARISON (vs Current Solution)")
        print("="*100)
        
        base_result = results_list[0]  # Assume first is current solution
        
        for i in range(1, len(results_list)):
            result = results_list[i]
            print(f"\n{result['label']}:")
            print("-" * 100)
            
            mse_diff = result['mse_objective'] - base_result['mse_objective']
            mse_pct = (mse_diff / base_result['mse_objective']) * 100 if base_result['mse_objective'] > 0 else 0
            
            l1_diff = result['l1_distance'] - base_result['l1_distance']
            l1_pct = (l1_diff / base_result['l1_distance']) * 100 if base_result['l1_distance'] > 0 else 0
            
            rmse_diff = result['rmse'] - base_result['rmse']
            rmse_pct = (rmse_diff / base_result['rmse']) * 100 if base_result['rmse'] > 0 else 0
            
            max_diff = result['max_distance'] - base_result['max_distance']
            max_pct = (max_diff / base_result['max_distance']) * 100 if base_result['max_distance'] > 0 else 0
            
            print(f"   MSE Objective:    {mse_diff:+.6f}  ({mse_pct:+.2f}%)")
            print(f"   L1 Distance:      {l1_diff:+.6f}  ({l1_pct:+.2f}%)")
            print(f"   RMSE:             {rmse_diff:+.6f}  ({rmse_pct:+.2f}%)")
            print(f"   Max Distance:     {max_diff:+.6f}  ({max_pct:+.2f}%)")
            
            if mse_diff < 0:
                print(f"\n   ✅ {result['label']} has BETTER fit than current solution!")
            else:
                print(f"\n   ❌ {result['label']} has WORSE fit than current solution")
    
    print("\n" + "="*100)


def visualize_comparison(observed_points, results_list, output_dir='../results/figures'):
    """
    Create visualization comparing different parameter sets
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate curve points for all parameter sets
    t_plot = np.linspace(6, 60, 2000)
    
    # Create comparison plot
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    
    # Define colors for different curves
    colors = ['red', 'green', 'blue', 'orange', 'purple']
    
    # Left plot: All curves together
    ax1 = axes[0]
    ax1.scatter(observed_points[:, 0], observed_points[:, 1], 
                alpha=0.3, s=10, c='gray', label='Observed Data', zorder=1)
    
    for i, result in enumerate(results_list):
        curve_points = generate_curve_points(result['theta_rad'], result['M'], 
                                            result['X'], t_plot)
        ax1.plot(curve_points[:, 0], curve_points[:, 1], 
                color=colors[i % len(colors)], linewidth=2.5, 
                label=result['label'], alpha=0.8, zorder=2+i)
    
    ax1.set_xlabel('x', fontsize=12, fontweight='bold')
    ax1.set_ylabel('y', fontsize=12, fontweight='bold')
    ax1.set_title('Curve Comparison: All Parameter Sets', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10, loc='upper left')
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.set_aspect('equal', adjustable='box')
    
    # Right plot: Metrics comparison bar chart
    ax2 = axes[1]
    
    labels = [r['label'] for r in results_list]
    l1_values = [r['l1_distance'] for r in results_list]
    mse_values = [r['mse_objective'] for r in results_list]
    
    x = np.arange(len(labels))
    width = 0.35
    
    bars1 = ax2.bar(x - width/2, l1_values, width, label='L1 Distance', alpha=0.8, color='steelblue')
    bars2 = ax2.bar(x + width/2, [v*1000 for v in mse_values], width, 
                    label='MSE × 1000', alpha=0.8, color='coral')
    
    ax2.set_ylabel('Metric Value', fontsize=12, fontweight='bold')
    ax2.set_title('Fit Quality Comparison', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=15, ha='right')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}',
                    ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/parameter_comparison.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved visualization: {output_dir}/parameter_comparison.png")
    plt.close()
    
    # Create individual comparison plots
    for i, result in enumerate(results_list):
        if i == 0:  # Skip the first one (current solution) as it's already visualized
            continue
            
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Plot observed points
        ax.scatter(observed_points[:, 0], observed_points[:, 1], 
                  alpha=0.4, s=15, c='blue', label='Observed Data', zorder=2)
        
        # Plot current solution
        current_curve = generate_curve_points(results_list[0]['theta_rad'], 
                                             results_list[0]['M'], 
                                             results_list[0]['X'], t_plot)
        ax.plot(current_curve[:, 0], current_curve[:, 1], 
               'r-', linewidth=2.5, label='Current Solution', zorder=3, alpha=0.8)
        
        # Plot test curve
        test_curve = generate_curve_points(result['theta_rad'], result['M'], 
                                          result['X'], t_plot)
        ax.plot(test_curve[:, 0], test_curve[:, 1], 
               'g--', linewidth=2.5, label=result['label'], zorder=4, alpha=0.8)
        
        ax.set_xlabel('x', fontsize=11, fontweight='bold')
        ax.set_ylabel('y', fontsize=11, fontweight='bold')
        
        title = f"Comparison: {result['label']}\n"
        title += f"L1 Dist: Current={results_list[0]['l1_distance']:.6f}, "
        title += f"Test={result['l1_distance']:.6f}"
        ax.set_title(title, fontsize=12, fontweight='bold')
        
        ax.legend(fontsize=10, loc='upper left')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_aspect('equal', adjustable='box')
        
        plt.tight_layout()
        
        safe_label = result['label'].replace(' ', '_').replace('=', '').replace('/', '')
        plt.savefig(f'{output_dir}/comparison_{safe_label}.png', dpi=300, bbox_inches='tight')
        print(f"✓ Saved visualization: {output_dir}/comparison_{safe_label}.png")
        plt.close()


def main():
    """Main execution function"""
    print("\n" + "="*100)
    print("PARAMETRIC CURVE FITTING: PARAMETER COMPARISON TEST")
    print("="*100)
    
    # Get the script's directory and construct absolute paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    data_path = os.path.join(project_dir, 'data', 'xy_data.csv')
    
    # Load observed data
    print(f"\nLoading data from: {data_path}")
    data = pd.read_csv(data_path)
    observed_points = data[['x', 'y']].values
    print(f"✓ Loaded {len(observed_points)} observed points")
    
    # Define parameter sets to test
    print("\n" + "="*100)
    print("PARAMETER SETS TO TEST")
    print("="*100)
    
    # Current solution parameters (from solution.txt)
    theta_current = 0.523621  # radians
    M_current = 0.029998
    X_current = 55.001323
    
    print(f"\n1. Current Solution (from solution.txt):")
    print(f"   θ = {np.rad2deg(theta_current):.6f} degrees ({theta_current:.6f} radians)")
    print(f"   M = {M_current:.6f}")
    print(f"   X = {X_current:.6f}")
    
    # User-specified test parameters
    theta_test = np.pi / 6  # pi/6 radians = 30 degrees
    M_test = 0.03
    X_test = 55
    
    print(f"\n2. User Test Parameters:")
    print(f"   θ = {np.rad2deg(theta_test):.6f} degrees ({theta_test:.6f} radians)")
    print(f"   M = {M_test:.6f}")
    print(f"   X = {X_test:.6f}")
    
    # Evaluate both parameter sets
    print("\n" + "="*100)
    print("EVALUATING PARAMETER SETS...")
    print("="*100)
    
    results = []
    
    # Evaluate current solution
    print("\nEvaluating current solution...")
    current_result = evaluate_parameters(theta_current, M_current, X_current, 
                                        observed_points, "Current Solution")
    results.append(current_result)
    
    # Evaluate user test parameters
    print("Evaluating user test parameters...")
    test_result = evaluate_parameters(theta_test, M_test, X_test, 
                                     observed_points, "User Test (θ=π/6, M=0.03, X=55)")
    results.append(test_result)
    
    # Print comparison
    print_comparison(results)
    
    # Generate visualizations
    print("\n" + "="*100)
    print("GENERATING VISUALIZATIONS...")
    print("="*100)
    figures_dir = os.path.join(project_dir, 'results', 'figures')
    visualize_comparison(observed_points, results, figures_dir)
    
    # Summary
    print("\n" + "="*100)
    print("SUMMARY")
    print("="*100)
    
    if test_result['l1_distance'] < current_result['l1_distance']:
        print("\n✅ The user test parameters produce a BETTER fit than the current solution!")
        print(f"   L1 Distance improvement: {current_result['l1_distance'] - test_result['l1_distance']:.6f}")
    else:
        print("\n❌ The current solution has a BETTER fit than the user test parameters")
        print(f"   L1 Distance difference: {test_result['l1_distance'] - current_result['l1_distance']:.6f}")
    
    print("\n✅ Parameter comparison complete!")
    print("="*100 + "\n")


if __name__ == "__main__":
    main()
