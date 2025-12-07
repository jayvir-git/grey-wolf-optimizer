# Grey Wolf Optimizer (GWO) - Implementation and Evaluation

A complete Python implementation and experimental evaluation of the Grey Wolf Optimizer algorithm for a graduate-level AI optimization course.

## Project Overview

This project implements the Grey Wolf Optimizer (GWO), a nature-inspired metaheuristic optimization algorithm based on the social hierarchy and hunting behavior of grey wolves. The implementation follows the original paper by Mirjalili et al. (2014) and includes:

- Complete GWO algorithm implementation
- Five standard benchmark functions (Sphere, Rosenbrock, Rastrigin, Ackley, Griewank)
- Comprehensive experimental framework
- Statistical analysis and visualization tools
- Detailed project report (≤8 pages)

## Project Structure

```
ai-project/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── Grey Wolf Optimizer.pdf           # Original GWO paper (reference)
│
├── src/                              # Source code
│   ├── __init__.py
│   ├── gwo.py                        # Core GWO implementation
│   ├── benchmark_functions.py        # Benchmark function definitions
│   └── utils.py                      # Utility functions (plotting, saving)
│
├── experiments/                       # Experiment scripts
│   ├── run_benchmarks.py             # Main experiment script (CLI)
│   └── gwo_experiments.ipynb         # Interactive Jupyter notebook
│
├── results/                          # Results directory
│   ├── raw/                          # CSV files with raw results
│   └── figures/                      # Generated plots (convergence, boxplots)
│
└── report/                           # Project report
    └── report.md                     # Main report (Markdown format)
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Setup

1. Clone or download this repository.

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

This will install:
- `numpy` - Numerical computations
- `pandas` - Data handling
- `matplotlib` - Plotting and visualization
- `jupyter` - For running the notebook (optional)

## Usage

### Running Experiments via Command Line

The main experiment script can be run from the command line:

```bash
# Run all benchmark functions with default settings (30 runs, 30 wolves, 500 iterations)
python experiments/run_benchmarks.py

# Run specific functions
python experiments/run_benchmarks.py --functions sphere rastrigin ackley

# Customize parameters
python experiments/run_benchmarks.py --runs 50 --wolves 40 --iterations 1000

# Set custom dimension
python experiments/run_benchmarks.py --dim 20

# Set random seed for reproducibility
python experiments/run_benchmarks.py --seed 123
```

**Command-line options:**
- `--functions`: Functions to test (choices: sphere, rosenbrock, rastrigin, ackley, griewank, all). Default: all
- `--runs`: Number of independent runs per function. Default: 30
- `--wolves`: Population size (number of wolves). Default: 30
- `--iterations`: Maximum number of iterations. Default: 500
- `--dim`: Dimension of search space. Default: function-specific (usually 30)
- `--seed`: Base random seed. Default: 42

### Using the Jupyter Notebook

For interactive exploration and visualization:

```bash
# Start Jupyter notebook
jupyter notebook

# Then open: experiments/gwo_experiments.ipynb
```

The notebook includes:
- Example runs on different benchmark functions
- Convergence visualization
- Statistical analysis across multiple runs
- Comparison plots across functions

### Programmatic Usage

You can also use the GWO implementation directly in your Python code:

```python
import numpy as np
from src.gwo import GreyWolfOptimizer
from src.benchmark_functions import sphere, get_function_info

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

To convert the Markdown report to PDF, you have several options:

### Option 1: Using Pandoc (if installed)

If you have Pandoc installed:
```bash
pandoc report/report.md -o report/report.pdf --pdf-engine=pdflatex
```

**Installing Pandoc:**
- **Windows**: Download from [pandoc.org/installing.html](https://pandoc.org/installing.html) or use Chocolatey: `choco install pandoc`
- **Mac**: `brew install pandoc`
- **Linux**: `sudo apt-get install pandoc` (Ubuntu/Debian) or `sudo yum install pandoc` (RHEL/CentOS)

### Option 2: Using Python (markdown + reportlab) - Simple

Install dependencies (no system libraries required):
```bash
pip install markdown reportlab
```

Then run:
```bash
python scripts/convert_report_to_pdf_simple.py
```

**Note**: This creates a basic PDF. For better formatting, use Option 1 (VS Code) or Option 3 (Online tools).

### Option 3: Using Online Tools

Upload `report/report.md` to online converters:
- [Markdown to PDF](https://www.markdowntopdf.com/)
- [Dillinger](https://dillinger.io/) (export as PDF)
- [CloudConvert](https://cloudconvert.com/md-to-pdf)

### Option 4: Using VS Code

1. Install the "Markdown PDF" extension in VS Code
2. Open `report/report.md`
3. Right-click → "Markdown PDF: Export (pdf)"

### Option 5: Using Browser Print

1. Open `report/report.md` in a Markdown viewer (VS Code, GitHub, etc.)
2. Use browser print (Ctrl+P) and "Save as PDF"

The report is designed to fit within 8 pages when rendered as PDF, including figures and tables.

## Algorithm Details

The Grey Wolf Optimizer simulates the social hierarchy and hunting behavior of grey wolves:

1. **Social Hierarchy**: Alpha (best), Beta (second-best), Delta (third-best), Omega (rest)
2. **Encircling**: Wolves encircle prey using coefficient vectors A and C
3. **Hunting**: Positions updated based on alpha, beta, and delta positions
4. **Attacking**: Parameter `a` decreases linearly from 2 to 0, balancing exploration and exploitation

For detailed mathematical formulations, see the original paper (`Grey Wolf Optimizer.pdf`) or the project report.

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

## Contact

For questions or issues, please refer to the project report or the original GWO paper.

---

**Note**: This is a complete, self-contained project suitable for submission to a graduate-level AI optimization course. All code is properly commented and follows Python best practices.

