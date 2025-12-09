# Grey Wolf Optimizer (GWO) - Implementation and Evaluation

A Python implementation and experimental evaluation of the Grey Wolf Optimizer algorithm for a graduate-level AI optimization course.

## Project Overview

This project implements the **Grey Wolf Optimizer (GWO)**, a nature-inspired metaheuristic optimization algorithm based on the social hierarchy and hunting behavior of grey wolves. The algorithm uses alpha, beta, and delta wolves (the three best solutions) to guide the search through the solution space.

The project includes:
- Complete GWO algorithm implementation
- Five standard benchmark functions (Sphere, Rosenbrock, Rastrigin, Ackley, Griewank)
- Experimental framework for running multiple independent runs
- Statistical analysis and visualization tools
- Detailed project report

## Project Structure

```
ai-project/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
│
├── gwo.py                       # Grey Wolf Optimizer implementation
├── benchmarks.py                # Benchmark function definitions
├── experiment.py                # Experiment runner and plotting functions
├── run.py                       # Command-line entry point
│
├── results/                     # Results directory
│   ├── raw/                     # CSV files with raw results
│   └── figures/                 # Generated plots (convergence, boxplots)
│
└── report/                       # Project report
    └── report.md                # Main report (Markdown format)
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Setup

1. Install required dependencies:
```bash
pip install -r requirements.txt
```

This will install:
- `numpy` - Numerical computations
- `pandas` - Data handling
- `matplotlib` - Plotting and visualization

## Usage

### Running Experiments via Command Line

The main experiment script can be run from the command line:

```bash
# Run all benchmark functions with default settings (30 runs, 30 wolves, 500 iterations)
python run.py

# Run specific functions
python run.py --functions sphere rastrigin ackley

# Customize parameters
python run.py --runs 50 --wolves 40 --iterations 1000

# Set custom dimension
python run.py --dim 20

# Set random seed for reproducibility
python run.py --seed 123
```

**Command-line options:**
- `--functions`: Functions to test (choices: sphere, rosenbrock, rastrigin, ackley, griewank, all). Default: all
- `--runs`: Number of independent runs per function. Default: 30
- `--wolves`: Population size (number of wolves). Default: 30
- `--iterations`: Maximum number of iterations. Default: 500
- `--dim`: Dimension of search space. Default: function-specific (usually 30)
- `--seed`: Base random seed. Default: 42

### Programmatic Usage

You can also use the GWO implementation directly in your Python code:

```python
import numpy as np
from gwo import GreyWolfOptimizer
from benchmarks import sphere

# Define objective function
def my_objective(x):
    return np.sum(x**2)

# Initialize GWO
gwo = GreyWolfOptimizer(
    obj_func=my_objective,
    dim=30,
    lb=-5.12,
    ub=5.12,
    num_wolves=30,
    max_iter=500,
    seed=42
)

# Run optimization
best_position, best_fitness, convergence = gwo.optimize()

print(f"Best fitness: {best_fitness}")
print(f"Best position: {best_position[:5]}...")  # Show first 5 dimensions
```

## Results

After running experiments, results are saved in:

- **`results/raw/`**: CSV files containing detailed results for each function
  - Format: `gwo_{function_name}_results.csv`
  - Contains: run number, best fitness, best position, convergence curve

- **`results/figures/`**: Generated plots
  - `convergence_gwo_{function_name}.png`: Convergence curves
  - `boxplot_gwo_{function_name}.png`: Distribution of final fitness values

The script also prints a summary table to the console with statistics (mean, median, std, best, worst) for each function.

## Report

The project report is located in `report/report.md`. It includes:

- Abstract and Introduction
- Background on GWO theory
- Methodology and experimental setup
- Results and analysis
- Discussion and conclusions
- References

To convert the Markdown report to PDF, you can use:

- **Pandoc**: `pandoc report/report.md -o report/report.pdf --pdf-engine=pdflatex`
- **VS Code**: Install "Markdown PDF" extension and export
- **Online tools**: Upload to markdowntopdf.com or similar services
- **Browser**: Open in a Markdown viewer and print to PDF

The report is designed to fit within 8 pages when rendered as PDF, including figures and tables.

## Algorithm Details

The Grey Wolf Optimizer simulates the social hierarchy and hunting behavior of grey wolves:

1. **Social Hierarchy**: Alpha (best), Beta (second-best), Delta (third-best), Omega (rest)
2. **Encircling**: Wolves encircle prey using coefficient vectors A and C
3. **Hunting**: Positions updated based on alpha, beta, and delta positions
4. **Attacking**: Parameter `a` decreases linearly from 2 to 0, balancing exploration and exploitation

For detailed mathematical formulations, see the original paper or the project report.

## Benchmark Functions

Five benchmark functions are implemented:

| Function     | Type              | Domain        | Global Minimum |
|--------------|-------------------|---------------|----------------|
| Sphere       | Unimodal          | [-5.12, 5.12] | 0 at origin    |
| Rosenbrock   | Unimodal          | [-5, 10]      | 0 at (1,...,1) |
| Rastrigin    | Multimodal        | [-5.12, 5.12] | 0 at origin    |
| Ackley       | Multimodal        | [-32, 32]     | 0 at origin    |
| Griewank     | Multimodal        | [-600, 600]   | 0 at origin    |

## Reproducibility

All experiments use fixed random seeds for reproducibility:
- Base seed: 42 (configurable via `--seed`)
- Each run uses `seed + run_number` to ensure different but reproducible initializations

## Citation

If you use this implementation, please cite the original GWO paper:

```
Mirjalili, S., Mirjalili, S. M., & Lewis, A. (2014). 
Grey wolf optimizer. Advances in Engineering Software, 69, 46-61.
```

## License

This project is created for educational purposes as part of a graduate-level AI course.
