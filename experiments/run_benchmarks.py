"""
Main experiment script for evaluating Grey Wolf Optimizer on benchmark functions.

This script runs GWO on multiple benchmark functions with multiple independent runs
to capture statistical variability. Results are saved to CSV files and plots are generated.
"""

import sys
import os
from pathlib import Path

# Add parent directory to path to import src modules
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from src.gwo import GreyWolfOptimizer
from src.benchmark_functions import BENCHMARK_FUNCTIONS, get_function_info
from src.utils import save_results, plot_convergence, plot_boxplot, print_summary_table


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
    
    Parameters
    ----------
    function_names : list, optional
        List of function names to test. If None, tests all functions.
    num_runs : int, default=30
        Number of independent runs per function.
    num_wolves : int, default=30
        Population size (number of wolves).
    max_iter : int, default=500
        Maximum number of iterations.
    dim : int, optional
        Dimension of the search space. If None, uses default for each function.
    seed : int, default=42
        Base random seed (each run uses seed + run_number).
    
    Returns
    -------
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


def main():
    """Main entry point for the experiment script."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Run Grey Wolf Optimizer experiments on benchmark functions'
    )
    parser.add_argument(
        '--functions',
        nargs='+',
        choices=list(BENCHMARK_FUNCTIONS.keys()) + ['all'],
        default=['all'],
        help='Functions to test (default: all)'
    )
    parser.add_argument(
        '--runs',
        type=int,
        default=30,
        help='Number of independent runs per function (default: 30)'
    )
    parser.add_argument(
        '--wolves',
        type=int,
        default=30,
        help='Population size / number of wolves (default: 30)'
    )
    parser.add_argument(
        '--iterations',
        type=int,
        default=500,
        help='Maximum number of iterations (default: 500)'
    )
    parser.add_argument(
        '--dim',
        type=int,
        default=None,
        help='Dimension of search space (default: function-specific)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Base random seed (default: 42)'
    )
    
    args = parser.parse_args()
    
    # Handle 'all' option
    if 'all' in args.functions:
        function_names = None
    else:
        function_names = args.functions
    
    # Run experiments
    summary_stats = run_experiments(
        function_names=function_names,
        num_runs=args.runs,
        num_wolves=args.wolves,
        max_iter=args.iterations,
        dim=args.dim,
        seed=args.seed
    )
    
    # Print overall summary table
    if function_names is None:
        function_names = list(BENCHMARK_FUNCTIONS.keys())
    print_summary_table(summary_stats, function_names)
    
    print("\nExperiments completed successfully!")
    print(f"Results saved in: results/raw/")
    print(f"Plots saved in: results/figures/")


if __name__ == "__main__":
    main()

