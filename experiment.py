"""
Experiment Runner for Grey Wolf Optimizer

This file contains functions to run GWO experiments on benchmark functions,
save results to CSV, and generate plots (convergence curves and boxplots).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Dict, Any

from gwo import GreyWolfOptimizer
from benchmarks import BENCHMARK_FUNCTIONS, get_function_info


def save_results(
    results: List[Dict[str, Any]],
    filename: str,
    output_dir: str = "results/raw"
) -> None:
    """
    Save experiment results to CSV file.
    
    Parameters:
    -----------
    results : list of dict
        List of result dictionaries with keys like 'run', 'best_fitness', etc.
    filename : str
        Output filename (saved in output_dir).
    output_dir : str
        Directory to save the file.
    """
    # Create directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Convert to DataFrame and save
    df = pd.DataFrame(results)
    filepath = Path(output_dir) / filename
    df.to_csv(filepath, index=False)
    print(f"Results saved to {filepath}")


def plot_convergence(
    convergence_curves: List[List[float]],
    function_name: str,
    output_dir: str = "results/figures"
) -> None:
    """
    Plot convergence curves for multiple runs.
    
    Shows individual runs (transparent), mean curve, and best curve.
    Uses log scale on y-axis for better visualization.
    """
    # Create directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    plt.figure(figsize=(10, 6))
    
    # Plot individual runs (transparent gray lines)
    for curve in convergence_curves:
        plt.plot(curve, alpha=0.2, color='gray', linewidth=0.5)
    
    # Plot mean convergence across all runs
    if len(convergence_curves) > 0:
        max_len = max(len(c) for c in convergence_curves)
        mean_curve = []
        for i in range(max_len):
            values = [c[i] for c in convergence_curves if i < len(c)]
            if values:
                mean_curve.append(np.mean(values))
        plt.plot(mean_curve, 'b-', linewidth=2, label='Mean')
    
    # Plot best convergence (best value at each iteration across all runs)
    if len(convergence_curves) > 0:
        max_len = max(len(c) for c in convergence_curves)
        best_curve = []
        for i in range(max_len):
            values = [c[i] for c in convergence_curves if i < len(c)]
            if values:
                best_curve.append(np.min(values))
        plt.plot(best_curve, 'r--', linewidth=2, label='Best')
    
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Best Fitness', fontsize=12)
    plt.title(f'GWO Convergence: {function_name.capitalize()} Function', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')  # Log scale for better visualization
    
    # Save figure
    filepath = Path(output_dir) / f"convergence_gwo_{function_name}.png"
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Convergence plot saved to {filepath}")


def plot_boxplot(
    final_fitnesses: List[float],
    function_name: str,
    output_dir: str = "results/figures"
) -> None:
    """
    Create boxplot of final fitness values across runs.
    
    Shows the distribution of final best fitness values from multiple runs.
    """
    # Create directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    plt.figure(figsize=(8, 6))
    plt.boxplot(final_fitnesses, vert=True)
    plt.ylabel('Final Best Fitness', fontsize=12)
    plt.title(f'GWO Final Fitness Distribution: {function_name.capitalize()} Function', 
              fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')
    plt.yscale('log')
    
    # Save figure
    filepath = Path(output_dir) / f"boxplot_gwo_{function_name}.png"
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Boxplot saved to {filepath}")


def print_summary_table(
    summary_stats: Dict[str, Dict[str, float]],
    function_names: List[str]
) -> None:
    """
    Print a formatted summary table of results.
    
    Shows mean, median, std, best, and worst for each function.
    """
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    print(f"{'Function':<15} {'Mean':<15} {'Median':<15} {'Std':<15} {'Best':<15} {'Worst':<15}")
    print("-"*80)
    
    for func_name in function_names:
        if func_name in summary_stats:
            stats = summary_stats[func_name]
            print(f"{func_name:<15} "
                  f"{stats['mean']:<15.6e} "
                  f"{stats['median']:<15.6e} "
                  f"{stats['std']:<15.6e} "
                  f"{stats['best']:<15.6e} "
                  f"{stats['worst']:<15.6e}")
    
    print("="*80 + "\n")


def run_experiments(
    function_names: list = None,
    num_runs: int = 30,
    num_wolves: int = 30,
    max_iter: int = 500,
    dim: int = None,
    seed: int = 42
) -> dict:
    """
    Run GWO experiments on benchmark functions.
    
    Runs multiple independent runs per function, saves results to CSV,
    generates plots, and computes summary statistics.
    
    Parameters:
    -----------
    function_names : list, optional
        List of function names to test. If None, tests all functions.
    num_runs : int
        Number of independent runs per function. Default: 30.
    num_wolves : int
        Population size (number of wolves). Default: 30.
    max_iter : int
        Maximum number of iterations. Default: 500.
    dim : int, optional
        Dimension of the search space. If None, uses default for each function.
    seed : int
        Base random seed (each run uses seed + run_number). Default: 42.
    
    Returns:
    --------
    dict
        Dictionary containing summary statistics for each function.
    """
    if function_names is None:
        function_names = list(BENCHMARK_FUNCTIONS.keys())
    
    summary_stats = {}
    
    print("="*80)
    print("GREY WOLF OPTIMIZER - BENCHMARK EXPERIMENTS")
    print("="*80)
    print(f"Number of runs per function: {num_runs}")
    print(f"Population size: {num_wolves}")
    print(f"Maximum iterations: {max_iter}")
    print("="*80 + "\n")
    
    for func_name in function_names:
        print(f"\nRunning experiments on {func_name.upper()} function...")
        print("-" * 80)
        
        # Get function information
        func, lb, ub, default_dim, description = get_function_info(func_name)
        use_dim = dim if dim is not None else default_dim
        
        print(f"Function: {func_name}")
        print(f"Description: {description}")
        print(f"Dimension: {use_dim}")
        print(f"Bounds: [{lb}, {ub}]")
        
        # Storage for results
        all_results = []
        all_convergence_curves = []
        all_final_fitnesses = []
        
        # Run multiple independent experiments
        for run in range(num_runs):
            # Set seed for reproducibility (different seed for each run)
            run_seed = seed + run
            
            # Initialize GWO
            gwo = GreyWolfOptimizer(
                obj_func=func,
                dim=use_dim,
                lb=lb,
                ub=ub,
                num_wolves=num_wolves,
                max_iter=max_iter,
                seed=run_seed
            )
            
            # Run optimization
            best_pos, best_fitness, convergence_curve = gwo.optimize()
            
            # Store results
            all_results.append({
                'run': run + 1,
                'best_fitness': best_fitness,
                'best_position': best_pos.tolist(),
                'convergence_curve': convergence_curve
            })
            all_convergence_curves.append(convergence_curve)
            all_final_fitnesses.append(best_fitness)
            
            # Print progress
            if (run + 1) % 10 == 0:
                print(f"  Completed {run + 1}/{num_runs} runs...")
        
        # Calculate summary statistics
        final_fitnesses = np.array(all_final_fitnesses)
        summary_stats[func_name] = {
            'mean': np.mean(final_fitnesses),
            'median': np.median(final_fitnesses),
            'std': np.std(final_fitnesses),
            'best': np.min(final_fitnesses),
            'worst': np.max(final_fitnesses)
        }
        
        # Save results to CSV
        save_results(all_results, f"gwo_{func_name}_results.csv")
        
        # Generate plots
        plot_convergence(all_convergence_curves, func_name)
        plot_boxplot(all_final_fitnesses, func_name)
        
        # Print function summary
        stats = summary_stats[func_name]
        print(f"\n{func_name.upper()} Results:")
        print(f"  Mean:   {stats['mean']:.6e}")
        print(f"  Median: {stats['median']:.6e}")
        print(f"  Std:    {stats['std']:.6e}")
        print(f"  Best:   {stats['best']:.6e}")
        print(f"  Worst:  {stats['worst']:.6e}")
    
    return summary_stats

