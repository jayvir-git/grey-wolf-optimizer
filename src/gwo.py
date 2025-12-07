"""
Grey Wolf Optimizer (GWO) Implementation

This module implements the Grey Wolf Optimizer algorithm as described in:
Mirjalili, S., Mirjalili, S. M., & Lewis, A. (2014). Grey wolf optimizer.
Advances in Engineering Software, 69, 46-61.

The algorithm simulates the social hierarchy and hunting behavior of grey wolves.
"""

import numpy as np
from typing import Callable, Tuple, List, Optional


class GreyWolfOptimizer:
    """
    Grey Wolf Optimizer (GWO) for continuous optimization problems.
    
    The algorithm models the leadership hierarchy of grey wolves (alpha, beta, delta)
    and their hunting behavior: encircling, hunting, and attacking prey.
    
    Parameters
    ----------
    obj_func : callable
        Objective function to minimize. Must accept a numpy array of shape (dim,)
        and return a scalar value.
    dim : int
        Dimension of the search space.
    lb : float or array-like
        Lower bounds for each dimension. If scalar, same bound for all dimensions.
    ub : float or array-like
        Upper bounds for each dimension. If scalar, same bound for all dimensions.
    num_wolves : int, default=30
        Population size (number of wolves).
    max_iter : int, default=500
        Maximum number of iterations.
    seed : int, optional
        Random seed for reproducibility.
    
    Attributes
    ----------
    alpha_pos : ndarray
        Position of the alpha wolf (best solution found).
    alpha_score : float
        Fitness value of the alpha wolf.
    beta_pos : ndarray
        Position of the beta wolf (second best solution).
    beta_score : float
        Fitness value of the beta wolf.
    delta_pos : ndarray
        Position of the delta wolf (third best solution).
    delta_score : float
        Fitness value of the delta wolf.
    convergence_curve : list
        History of best fitness values per iteration.
    """
    
    def __init__(
        self,
        obj_func: Callable[[np.ndarray], float],
        dim: int,
        lb: float | np.ndarray,
        ub: float | np.ndarray,
        num_wolves: int = 30,
        max_iter: int = 500,
        seed: Optional[int] = None
    ):
        self.obj_func = obj_func
        self.dim = dim
        self.num_wolves = num_wolves
        self.max_iter = max_iter
        
        # Convert bounds to arrays if scalar
        if isinstance(lb, (int, float)):
            self.lb = np.full(dim, lb)
        else:
            self.lb = np.array(lb)
            
        if isinstance(ub, (int, float)):
            self.ub = np.full(dim, ub)
        else:
            self.ub = np.array(ub)
        
        # Set random seed
        if seed is not None:
            np.random.seed(seed)
        
        # Initialize wolves' positions randomly within bounds
        self.positions = np.random.uniform(
            low=self.lb,
            high=self.ub,
            size=(self.num_wolves, self.dim)
        )
        
        # Initialize fitness values
        self.fitness = np.array([self.obj_func(pos) for pos in self.positions])
        
        # Initialize alpha, beta, delta wolves (sorted by fitness)
        self._update_leader_wolves()
        
        # Convergence history
        self.convergence_curve = []
    
    def _update_leader_wolves(self):
        """
        Update the positions and fitness values of alpha, beta, and delta wolves
        based on current population fitness.
        """
        # Sort wolves by fitness (minimization)
        sorted_indices = np.argsort(self.fitness)
        
        # Alpha (best)
        self.alpha_pos = self.positions[sorted_indices[0]].copy()
        self.alpha_score = self.fitness[sorted_indices[0]]
        
        # Beta (second best)
        self.beta_pos = self.positions[sorted_indices[1]].copy()
        self.beta_score = self.fitness[sorted_indices[1]]
        
        # Delta (third best)
        self.delta_pos = self.positions[sorted_indices[2]].copy()
        self.delta_score = self.fitness[sorted_indices[2]]
    
    def _encircle_prey(self, a: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate encircling behavior parameters A and C.
        
        Parameters
        ----------
        a : float
            Linearly decreasing parameter from 2 to 0 over iterations.
        
        Returns
        -------
        A : ndarray
            Encircling coefficient A (shape: (num_wolves, dim))
        C : ndarray
            Encircling coefficient C (shape: (num_wolves, dim))
        """
        # A = 2 * a * r1 - a, where r1 is random in [0, 1]
        r1 = np.random.rand(self.num_wolves, self.dim)
        A = 2 * a * r1 - a
        
        # C = 2 * r2, where r2 is random in [0, 1]
        r2 = np.random.rand(self.num_wolves, self.dim)
        C = 2 * r2
        
        return A, C
    
    def _update_position(self, a: float):
        """
        Update positions of all wolves based on alpha, beta, and delta positions.
        
        This implements the hunting behavior where wolves update their positions
        based on the positions of the three leader wolves.
        
        Parameters
        ----------
        a : float
            Linearly decreasing parameter from 2 to 0.
        """
        # Calculate A and C for encircling behavior
        A, C = self._encircle_prey(a)
        
        # Update each wolf's position
        for i in range(self.num_wolves):
            # Calculate distances and new positions relative to alpha, beta, delta
            # Alpha component
            D_alpha = np.abs(C[0, :] * self.alpha_pos - self.positions[i])
            X1 = self.alpha_pos - A[0, :] * D_alpha
            
            # Beta component
            D_beta = np.abs(C[1, :] * self.beta_pos - self.positions[i])
            X2 = self.beta_pos - A[1, :] * D_beta
            
            # Delta component
            D_delta = np.abs(C[2, :] * self.delta_pos - self.positions[i])
            X3 = self.delta_pos - A[2, :] * D_delta
            
            # New position is the average of the three components
            new_position = (X1 + X2 + X3) / 3.0
            
            # Apply bounds constraint
            new_position = np.clip(new_position, self.lb, self.ub)
            
            # Update position
            self.positions[i] = new_position
            
            # Evaluate new fitness
            self.fitness[i] = self.obj_func(new_position)
    
    def optimize(self) -> Tuple[np.ndarray, float, List[float]]:
        """
        Execute the Grey Wolf Optimizer algorithm.
        
        Returns
        -------
        best_position : ndarray
            Best solution found (alpha wolf position).
        best_fitness : float
            Best fitness value found (alpha wolf fitness).
        convergence_curve : list
            History of best fitness values per iteration.
        """
        self.convergence_curve = []
        
        # Main optimization loop
        for iter_num in range(self.max_iter):
            # Parameter 'a' decreases linearly from 2 to 0
            # This controls the balance between exploration and exploitation
            a = 2 - (2 * iter_num / self.max_iter)
            
            # Update positions of all wolves
            self._update_position(a)
            
            # Update leader wolves (alpha, beta, delta)
            self._update_leader_wolves()
            
            # Record convergence
            self.convergence_curve.append(self.alpha_score)
            
            # Optional: print progress (commented out for batch runs)
            # if (iter_num + 1) % 100 == 0:
            #     print(f"Iteration {iter_num + 1}/{self.max_iter}, Best Fitness: {self.alpha_score:.6e}")
        
        return self.alpha_pos.copy(), self.alpha_score, self.convergence_curve.copy()

