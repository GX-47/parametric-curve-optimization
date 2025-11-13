"""
This script finds the optimal parameters θ, M, and X for the parametric equations:
x = t·cos(θ) - e^(M|t|)·sin(0.3t)·sin(θ) + X
y = 42 + t·sin(θ) + e^(M|t|)·sin(0.3t)·cos(θ)

Where t ∈ (6, 60)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize, differential_evolution
from scipy.spatial.distance import cdist
import warnings
import os

warnings.filterwarnings('ignore')


def parametric_curve(t, theta, M, X):
    """Calculate (x, y) for given t and parameters"""
    x = t * np.cos(theta) - np.exp(M * np.abs(t)) * np.sin(0.3 * t) * np.sin(theta) + X
    y = 42 + t * np.sin(theta) + np.exp(M * np.abs(t)) * np.sin(0.3 * t) * np.cos(theta)
    return x, y


def generate_curve_points(theta, M, X, t_values):
    """Generate curve points for given parameters and t values"""
    x_vals, y_vals = parametric_curve(t_values, theta, M, X)
    return np.column_stack([x_vals, y_vals])


def objective_function(params, observed_points):
    """
    Objective: Minimize mean squared distance from observed points to curve
    Uses dense sampling of t to find closest points
    """
    theta, M, X = params
    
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


def optimize_parameters(observed_points, verbose=True):
    """
    Main optimization function using multi-stage approach:
    1. Global optimization with Differential Evolution
    2. Local refinement with L-BFGS-B
    3. Multi-start verification
    """
    # Define bounds: theta (0-50 degrees in radians), M (-0.05, 0.05), X (0, 100)
    bounds = [
        (0, np.deg2rad(50)),  # theta in radians
        (-0.05, 0.05),         # M
        (0, 100)               # X
    ]
    
    if verbose:
        print("="*70)
        print("STEP 1: Global Optimization with Differential Evolution")
        print("="*70)
    
    # Global optimization
    result_de = differential_evolution(
        lambda params: objective_function(params, observed_points),
        bounds,
        strategy='best1bin',
        maxiter=1000,
        popsize=30,
        tol=1e-7,
        mutation=(0.5, 1),
        recombination=0.7,
        seed=42,
        disp=verbose,
        polish=True,
        workers=1
    )
    
    theta_de, M_de, X_de = result_de.x
    if verbose:
        print(f"\nGlobal Optimization Result:")
        print(f"θ = {np.rad2deg(theta_de):.6f} degrees ({theta_de:.6f} radians)")
        print(f"M = {M_de:.6f}")
        print(f"X = {X_de:.6f}")
        print(f"Objective (MSE): {result_de.fun:.6f}")
    
    # Local refinement
    if verbose:
        print("\n" + "="*70)
        print("STEP 2: Local Refinement")
        print("="*70)
    
    result_local = minimize(
        lambda params: objective_function(params, observed_points),
        [theta_de, M_de, X_de],
        method='L-BFGS-B',
        bounds=bounds,
        options={'maxiter': 1000, 'ftol': 1e-12}
    )
    
    theta_final, M_final, X_final = result_local.x
    if verbose:
        print(f"\nRefined Result:")
        print(f"θ = {np.rad2deg(theta_final):.6f} degrees ({theta_final:.6f} radians)")
        print(f"M = {M_final:.6f}")
        print(f"X = {X_final:.6f}")
        print(f"Objective (MSE): {result_local.fun:.6f}")
    
    # Multi-start verification
    if verbose:
        print("\n" + "="*70)
        print("STEP 3: Multi-start Verification")
        print("="*70)
    
    best_params = [theta_final, M_final, X_final]
    best_obj = result_local.fun
    
    starting_points = [
        [np.deg2rad(25), 0.025, 50],
        [np.deg2rad(30), 0.03, 55],
        [np.deg2rad(35), 0.035, 60],
        [np.deg2rad(20), 0.02, 45],
    ]
    
    converged_to_same = 0
    
    for i, start in enumerate(starting_points):
        result = minimize(
            lambda params: objective_function(params, observed_points),
            start,
            method='L-BFGS-B',
            bounds=bounds,
            options={'maxiter': 500, 'ftol': 1e-10}
        )
        
        if abs(result.fun - best_obj) < 1e-6:
            converged_to_same += 1
            if verbose:
                print(f"✓ Start {i+1}: Converged to same solution (obj = {result.fun:.6f})")
        elif result.fun < best_obj:
            best_obj = result.fun
            best_params = result.x
            if verbose:
                print(f"⭐ Start {i+1}: Found BETTER solution! (obj = {result.fun:.6f})")
        else:
            if verbose:
                print(f"  Start {i+1}: Different local minimum (obj = {result.fun:.6f})")
    
    if verbose:
        print(f"\n{'='*70}")
        if converged_to_same == len(starting_points):
            print("✅ VERIFICATION SUCCESSFUL!")
            print(f"All {len(starting_points)} starting points converged to the SAME solution.")
        print("="*70)
    
    return best_params, best_obj


def save_solution(theta, M, X, l1_dist, mse_obj, output_path='../results/solution.txt'):
    """Save solution to file"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    latex_submission = (
        f"\\left(t\\cdot\\cos({theta:.6f}) - "
        f"e^{{{M:.6f}\\left|t\\right|}}\\cdot\\sin(0.3t)\\sin({theta:.6f}) + {X:.6f}, "
        f"42 + t\\cdot\\sin({theta:.6f}) + "
        f"e^{{{M:.6f}\\left|t\\right|}}\\cdot\\sin(0.3t)\\cos({theta:.6f})\\right)"
    )
    
    submission = (
        f"(t·cos({theta:.6f}) - "
        f"e^({M:.6f}|t|)·sin(0.3t)·sin({theta:.6f}) + {X:.6f}, "
        f"42 + t·sin({theta:.6f}) + "
        f"e^({M:.6f}|t|)·sin(0.3t)·cos({theta:.6f}))"
    )
    
    with open(output_path, 'w') as f:
        f.write("PARAMETRIC CURVE FITTING SOLUTION\n")
        f.write("="*70 + "\n\n")
        f.write("Final Parameters:\n")
        f.write(f"θ = {np.rad2deg(theta):.6f} degrees\n")
        f.write(f"θ = {theta:.6f} radians\n")
        f.write(f"M = {M:.6f}\n")
        f.write(f"X = {X:.6f}\n\n")
        f.write("LaTeX Format (for submission):\n")
        f.write(latex_submission + "\n\n")
        f.write("Plain Format:\n")
        f.write(submission + "\n\n")
        f.write("Assessment Metrics:\n")
        f.write(f"L1 Distance: {l1_dist:.6f}\n")
        f.write(f"MSE Objective: {mse_obj:.6f}\n")
    
    print(f"✓ Saved solution to: {output_path}")


def visualize_solution(theta, M, X, observed_points, output_dir='../results/figures'):
    """Create comprehensive visualization"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate curve points
    t_plot = np.linspace(6, 60, 2000)
    predicted_curve = generate_curve_points(theta, M, X, t_plot)
    
    # Calculate distances
    t_sample = np.linspace(6, 60, 1000)
    predicted_points = generate_curve_points(theta, M, X, t_sample)
    distances = cdist(observed_points, predicted_points, metric='euclidean')
    min_distances = distances.min(axis=1)
    
    # Fitted curve vs observed data
    fig_comparison = plt.figure(figsize=(12, 8))
    ax_comp = fig_comparison.add_subplot(111)
    ax_comp.scatter(observed_points[:, 0], observed_points[:, 1], 
                alpha=0.4, s=15, c='blue', label='Observed Data', zorder=2)
    ax_comp.plot(predicted_curve[:, 0], predicted_curve[:, 1], 
             'r-', linewidth=2.5, label='Fitted Curve', zorder=3, alpha=0.8)
    ax_comp.set_xlabel('x', fontsize=11, fontweight='bold')
    ax_comp.set_ylabel('y', fontsize=11, fontweight='bold')
    ax_comp.set_title(f'Fitted Curve vs Observed Data | θ={np.rad2deg(theta):.3f}°, M={M:.5f}, X={X:.3f}', 
                  fontsize=12, fontweight='bold')
    ax_comp.legend(fontsize=10, loc='upper left')
    ax_comp.grid(True, alpha=0.3, linestyle='--')
    ax_comp.set_aspect('equal', adjustable='box')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/fitted_curve_vs_observed.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/fitted_curve_vs_observed.png")
    plt.close()
    
    # Comprehensive analysis
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    
    # Distance histogram
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.hist(min_distances, bins=50, color='orange', alpha=0.7, edgecolor='black', linewidth=0.8)
    ax1.axvline(np.mean(min_distances), color='red', linestyle='--', 
                linewidth=2, label=f'Mean: {np.mean(min_distances):.4f}')
    ax1.axvline(np.median(min_distances), color='green', linestyle='--', 
                linewidth=2, label=f'Median: {np.median(min_distances):.4f}')
    ax1.set_xlabel('Euclidean Distance', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax1.set_title('Point-to-Curve Distance Distribution', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Parametric components
    ax2 = fig.add_subplot(gs[0, 1])
    x_comp, y_comp = parametric_curve(t_plot, theta, M, X)
    ax2.plot(t_plot, x_comp, 'b-', linewidth=2, label='x(t)', alpha=0.7)
    ax2.plot(t_plot, y_comp, 'r-', linewidth=2, label='y(t)', alpha=0.7)
    ax2.set_xlabel('t', fontsize=12, fontweight='bold')
    ax2.set_ylabel('x(t), y(t)', fontsize=12, fontweight='bold')
    ax2.set_title('Parametric Components', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3, linestyle='--')
    
    # Residual plot
    best_t_values = []
    for obs_point in observed_points:
        dists = np.sqrt((predicted_curve[:, 0] - obs_point[0])**2 + 
                        (predicted_curve[:, 1] - obs_point[1])**2)
        best_idx = np.argmin(dists)
        best_t_values.append(t_plot[best_idx])
    
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.scatter(best_t_values, min_distances, alpha=0.5, s=10, c='purple')
    ax3.set_xlabel('t (estimated)', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Distance to Curve', fontsize=12, fontweight='bold')
    ax3.set_title('Residuals vs Parameter t', fontsize=13, fontweight='bold')
    ax3.grid(True, alpha=0.3, linestyle='--')
    ax3.axhline(y=np.mean(min_distances), color='r', linestyle='--', alpha=0.7)
    
    # Exponential term
    ax4 = fig.add_subplot(gs[1, 1])
    exp_term = np.exp(M * np.abs(t_plot))
    sin_term = np.sin(0.3 * t_plot)
    combined = exp_term * sin_term
    ax4.plot(t_plot, exp_term, 'g-', linewidth=2, label=f'e^({M:.5f}|t|)', alpha=0.7)
    ax4.plot(t_plot, sin_term, 'b--', linewidth=2, label='sin(0.3t)', alpha=0.7)
    ax4.plot(t_plot, combined, 'r-', linewidth=2, label='e^(M|t|)·sin(0.3t)', alpha=0.7)
    ax4.set_xlabel('t', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Value', fontsize=12, fontweight='bold')
    ax4.set_title('Exponential Modulation Term', fontsize=13, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3, linestyle='--')
    
    plt.suptitle('Parametric Curve Fitting: Complete Analysis', 
                 fontsize=16, fontweight='bold', y=0.995)
    plt.savefig(f'{output_dir}/parametric_curve_analysis.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/parametric_curve_analysis.png")
    plt.close()


def main():
    """Main execution function"""
    print("Parametric Curve Fitting Solution")
    print("="*70)
    
    # Get the script's directory and construct absolute paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    data_path = os.path.join(project_dir, 'data', 'xy_data.csv')
    
    # Load data
    print(f"\nLoading data from: {data_path}")
    data = pd.read_csv(data_path)
    observed_points = data[['x', 'y']].values
    print(f"✓ Loaded {len(observed_points)} observed points")
    
    # Optimize parameters
    best_params, best_obj = optimize_parameters(observed_points, verbose=True)
    theta_best, M_best, X_best = best_params
    
    # Compute assessment metric
    l1_dist = compute_l1_distance(theta_best, M_best, X_best, observed_points, n_uniform_samples=100)
    
    # Display results
    print("\n" + "="*70)
    print("FINAL SOLUTION")
    print("="*70)
    print("\n📊 Optimized Parameters:")
    print(f"  θ = {np.rad2deg(theta_best):.6f} degrees")
    print(f"  θ = {theta_best:.6f} radians")
    print(f"  M = {M_best:.6f}")
    print(f"  X = {X_best:.6f}")
    print(f"\n📈 Quality Metrics:")
    print(f"  Objective (MSE):              {best_obj:.6f}")
    print(f"  L1 Distance (Assessment):     {l1_dist:.6f}")
    print("="*70)
    
    # Save solution
    results_path = os.path.join(project_dir, 'results', 'solution.txt')
    save_solution(theta_best, M_best, X_best, l1_dist, best_obj, results_path)
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    figures_dir = os.path.join(project_dir, 'results', 'figures')
    visualize_solution(theta_best, M_best, X_best, observed_points, figures_dir)
    
    print("\n✅ Solution complete!")


if __name__ == "__main__":
    main()
