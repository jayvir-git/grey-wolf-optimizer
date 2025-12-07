"""
Utility functions for experiments and visualization.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Dict, Any


def save_results(
    results: List[Dict[str, Any]],
    filename: str,
    output_dir: str = "results/raw"
) -> None:
    """
    Save experiment results to CSV file.
    
    Parameters
    ----------
    results : list of dict
        List of result dictionaries, each containing keys like 'run', 'best_fitness',
        'best_position', 'convergence_curve'.
    filename : str
        Output filename (will be saved in output_dir).
    output_dir : str
        Directory to save the file.
    """
    # Create directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Convert to DataFrame
    df = pd.DataFrame(results)
    
    # Save to CSV
    filepath = Path(output_dir) / filename
    df.to_csv(filepath, index=False)
    print(f"Results saved to {filepath}")


def plot_convergence(
    convergence_curves: List[List[float]],
    function_name: str,
    output_dir: str = "results/figures",
    show_mean: bool = True,
    show_best: bool = True
) -> None:
    """
    Plot convergence curves for multiple runs.
    
    Parameters
    ----------
    convergence_curves : list of lists
        List of convergence curves (each is a list of fitness values per iteration).
    function_name : str
        Name of the function (for title and filename).
    output_dir : str
        Directory to save the plot.
    show_mean : bool
        Whether to show mean convergence curve.
    show_best : bool
        Whether to show best convergence curve.
    """
    # Create directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    plt.figure(figsize=(10, 6))
    
    # Plot individual runs (transparent)
    for curve in convergence_curves:
        plt.plot(curve, alpha=0.2, color='gray', linewidth=0.5)
    
    # Plot mean convergence
    if show_mean and len(convergence_curves) > 0:
        max_len = max(len(c) for c in convergence_curves)
        mean_curve = []
        for i in range(max_len):
            values = [c[i] for c in convergence_curves if i < len(c)]
            if values:
                mean_curve.append(np.mean(values))
        plt.plot(mean_curve, 'b-', linewidth=2, label='Mean')
    
    # Plot best convergence
    if show_best and len(convergence_curves) > 0:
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
    
    Parameters
    ----------
    final_fitnesses : list
        List of final best fitness values from multiple runs.
    function_name : str
        Name of the function (for title and filename).
    output_dir : str
        Directory to save the plot.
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
    
    Parameters
    ----------
    summary_stats : dict
        Dictionary mapping function names to statistics (mean, median, std, best, worst).
    function_names : list
        List of function names to include in the table.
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

