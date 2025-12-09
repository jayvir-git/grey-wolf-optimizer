"""
Simple command-line entry point for running GWO experiments.

Usage:
    python run.py --functions sphere rastrigin --runs 30 --wolves 30 --iterations 500 --seed 42
"""

import argparse
from experiment import run_experiments, print_summary_table
from benchmarks import BENCHMARK_FUNCTIONS


def main():
    """Main entry point for the experiment script."""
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

