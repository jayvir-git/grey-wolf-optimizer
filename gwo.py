"""
Grey Wolf Optimizer (GWO) Implementation

This file implements the Grey Wolf Optimizer algorithm, a nature-inspired
optimization algorithm based on the social hierarchy and hunting behavior of grey wolves.

The algorithm uses alpha, beta, and delta wolves (the three best solutions) to guide
the search, with other wolves updating their positions based on these leaders.
"""

import numpy as np
from typing import Callable, Tuple, List, Optional


class GreyWolfOptimizer:
    """
    Grey Wolf Optimizer for continuous optimization problems.
    
    The algorithm models the leadership hierarchy of grey wolves (alpha, beta, delta)
    and their hunting behavior: encircling, hunting, and attacking prey.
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
        """
        Initialize the Grey Wolf Optimizer.
        
        Parameters:
        -----------
        obj_func : callable
            Objective function to minimize. Takes a numpy array and returns a float.
        dim : int
            Dimension of the search space.
        lb : float or array
            Lower bounds for each dimension (scalar or array).
        ub : float or array
            Upper bounds for each dimension (scalar or array).
        num_wolves : int
            Population size (number of wolves). Default: 30.
        max_iter : int
            Maximum number of iterations. Default: 500.
        seed : int, optional
            Random seed for reproducibility.
        """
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
        
        # Evaluate initial fitness values
        self.fitness = np.array([self.obj_func(pos) for pos in self.positions])
        
        # Initialize alpha, beta, delta wolves (the three best)
        self._update_leader_wolves()
        
        # Track convergence history
        self.convergence_curve = []
    
    def _update_leader_wolves(self):
        """Update alpha, beta, and delta wolves based on current fitness values."""
        # Sort wolves by fitness (minimization - lower is better)
        sorted_indices = np.argsort(self.fitness)
        
        # Alpha is the best (lowest fitness)
        self.alpha_pos = self.positions[sorted_indices[0]].copy()
        self.alpha_score = self.fitness[sorted_indices[0]]
        
        # Beta is the second best
        self.beta_pos = self.positions[sorted_indices[1]].copy()
        self.beta_score = self.fitness[sorted_indices[1]]
        
        # Delta is the third best
        self.delta_pos = self.positions[sorted_indices[2]].copy()
        self.delta_score = self.fitness[sorted_indices[2]]
    
    def _encircle_prey(self, a: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate encircling behavior parameters A and C.
        
        These parameters control how wolves encircle the prey (best solution).
        Parameter 'a' decreases linearly from 2 to 0 over iterations.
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
        
        Each wolf updates its position by averaging the positions suggested by
        following alpha, beta, and delta wolves.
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
            
            # Make sure position stays within bounds
            new_position = np.clip(new_position, self.lb, self.ub)
            
            # Update position and evaluate fitness
            self.positions[i] = new_position
            self.fitness[i] = self.obj_func(new_position)
    
    def optimize(self) -> Tuple[np.ndarray, float, List[float]]:
        """
        Run the Grey Wolf Optimizer algorithm.
        
        Returns:
        --------
        best_position : ndarray
            Best solution found (alpha wolf position).
        best_fitness : float
            Best fitness value found (alpha wolf fitness).
        convergence_curve : list
            History of best fitness values per iteration.
        """
        self.convergence_curve = []
        
        # Main GWO loop: recompute parameter a, update positions, and record best solution
        for iter_num in range(self.max_iter):
            # Parameter 'a' decreases linearly from 2 to 0
            # This controls the balance between exploration (a large) and exploitation (a small)
            a = 2 - (2 * iter_num / self.max_iter)
            
            # Update positions of all wolves
            self._update_position(a)
            
            # Update leader wolves (alpha, beta, delta)
            self._update_leader_wolves()
            
            # Record the best fitness at this iteration
            self.convergence_curve.append(self.alpha_score)
        
        return self.alpha_pos.copy(), self.alpha_score, self.convergence_curve.copy()

