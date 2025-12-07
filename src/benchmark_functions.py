"""
Benchmark Functions for Optimization Testing

This module implements standard benchmark functions commonly used in
metaheuristic optimization algorithm evaluation. These functions are
used to test the performance of the Grey Wolf Optimizer.

All functions are implemented for minimization (global minimum = 0).
"""

import numpy as np
from typing import Tuple


def sphere(x: np.ndarray) -> float:
    """
    Sphere function (unimodal, separable).
    
    Mathematical form: f(x) = sum(x_i^2)
    Global minimum: f(0, 0, ..., 0) = 0
    Search domain: typically [-5.12, 5.12]^n
    
    Parameters
    ----------
    x : ndarray
        Input vector of dimension n.
    
    Returns
    -------
    float
        Function value at x.
    """
    return np.sum(x ** 2)


def rosenbrock(x: np.ndarray) -> float:
    """
    Rosenbrock function (unimodal, non-separable).
    
    Mathematical form: f(x) = sum(100*(x_{i+1} - x_i^2)^2 + (1 - x_i)^2)
    Global minimum: f(1, 1, ..., 1) = 0
    Search domain: typically [-5, 10]^n
    
    Parameters
    ----------
    x : ndarray
        Input vector of dimension n.
    
    Returns
    -------
    float
        Function value at x.
    """
    return np.sum(100.0 * (x[1:] - x[:-1]**2)**2 + (1 - x[:-1])**2)


def rastrigin(x: np.ndarray) -> float:
    """
    Rastrigin function (multimodal, separable).
    
    Mathematical form: f(x) = 10*n + sum(x_i^2 - 10*cos(2*pi*x_i))
    Global minimum: f(0, 0, ..., 0) = 0
    Search domain: typically [-5.12, 5.12]^n
    
    Parameters
    ----------
    x : ndarray
        Input vector of dimension n.
    
    Returns
    -------
    float
        Function value at x.
    """
    n = len(x)
    return 10 * n + np.sum(x**2 - 10 * np.cos(2 * np.pi * x))


def ackley(x: np.ndarray) -> float:
    """
    Ackley function (multimodal, non-separable).
    
    Mathematical form:
    f(x) = -20*exp(-0.2*sqrt(mean(x^2))) - exp(mean(cos(2*pi*x))) + 20 + e
    
    Global minimum: f(0, 0, ..., 0) = 0
    Search domain: typically [-32, 32]^n
    
    Parameters
    ----------
    x : ndarray
        Input vector of dimension n.
    
    Returns
    -------
    float
        Function value at x.
    """
    n = len(x)
    term1 = -20 * np.exp(-0.2 * np.sqrt(np.mean(x**2)))
    term2 = -np.exp(np.mean(np.cos(2 * np.pi * x)))
    return term1 + term2 + 20 + np.e


def griewank(x: np.ndarray) -> float:
    """
    Griewank function (multimodal, non-separable).
    
    Mathematical form:
    f(x) = 1 + (1/4000)*sum(x_i^2) - product(cos(x_i/sqrt(i)))
    
    Global minimum: f(0, 0, ..., 0) = 0
    Search domain: typically [-600, 600]^n
    
    Parameters
    ----------
    x : ndarray
        Input vector of dimension n.
    
    Returns
    -------
    float
        Function value at x.
    """
    n = len(x)
    sum_term = np.sum(x**2) / 4000.0
    prod_term = np.prod(np.cos(x / np.sqrt(np.arange(1, n + 1))))
    return 1 + sum_term - prod_term


# Dictionary mapping function names to their implementations and bounds
BENCHMARK_FUNCTIONS = {
    'sphere': {
        'func': sphere,
        'bounds': (-5.12, 5.12),
        'dim': 30,
        'description': 'Unimodal, separable'
    },
    'rosenbrock': {
        'func': rosenbrock,
        'bounds': (-5.0, 10.0),
        'dim': 30,
        'description': 'Unimodal, non-separable'
    },
    'rastrigin': {
        'func': rastrigin,
        'bounds': (-5.12, 5.12),
        'dim': 30,
        'description': 'Multimodal, separable'
    },
    'ackley': {
        'func': ackley,
        'bounds': (-32.0, 32.0),
        'dim': 30,
        'description': 'Multimodal, non-separable'
    },
    'griewank': {
        'func': griewank,
        'bounds': (-600.0, 600.0),
        'dim': 30,
        'description': 'Multimodal, non-separable'
    }
}


def get_function_info(func_name: str) -> Tuple[callable, float, float, int, str]:
    """
    Get function information by name.
    
    Parameters
    ----------
    func_name : str
        Name of the benchmark function.
    
    Returns
    -------
    func : callable
        Function implementation.
    lb : float
        Lower bound.
    ub : float
        Upper bound.
    dim : int
        Default dimension.
    description : str
        Function description.
    """
    if func_name not in BENCHMARK_FUNCTIONS:
        raise ValueError(f"Unknown function: {func_name}. Available: {list(BENCHMARK_FUNCTIONS.keys())}")
    
    info = BENCHMARK_FUNCTIONS[func_name]
    return info['func'], info['bounds'][0], info['bounds'][1], info['dim'], info['description']

