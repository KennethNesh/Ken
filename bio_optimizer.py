"""
Bio-Inspired Optimization Algorithms for Neural Network Training
Includes: PSO, Genetic Algorithm, Whale Optimization, and Hybrid approaches
"""

import numpy as np
import torch
import torch.nn as nn
from typing import List, Tuple, Callable, Optional, Dict
from abc import ABC, abstractmethod
import copy
import random

from config import BioOptimConfig, get_config


class BioOptimizer(ABC):
    """
    Abstract base class for bio-inspired optimizers
    """
    
    def __init__(self, 
                 model: nn.Module,
                 fitness_fn: Callable,
                 config: BioOptimConfig = None):
        """
        Initialize optimizer
        
        Args:
            model: Neural network model
            fitness_fn: Fitness function (lower is better)
            config: Optimization configuration
        """
        self.model = model
        self.fitness_fn = fitness_fn
        self.config = config or BioOptimConfig()
        
        # Extract parameter dimensions
        self.param_shapes = []
        self.param_sizes = []
        for param in model.parameters():
            self.param_shapes.append(param.shape)
            self.param_sizes.append(param.numel())
        
        self.total_params = sum(self.param_sizes)
        self.best_fitness = float('inf')
        self.best_position = None
        self.fitness_history = []
    
    def params_to_vector(self, model: nn.Module) -> np.ndarray:
        """Convert model parameters to a single vector"""
        return np.concatenate([p.detach().cpu().numpy().flatten() 
                              for p in model.parameters()])
    
    def vector_to_params(self, vector: np.ndarray, model: nn.Module):
        """Set model parameters from a vector"""
        idx = 0
        with torch.no_grad():
            for param, shape, size in zip(model.parameters(), 
                                          self.param_shapes, 
                                          self.param_sizes):
                param.data = torch.tensor(
                    vector[idx:idx + size].reshape(shape),
                    dtype=param.dtype,
                    device=param.device
                )
                idx += size
    
    def evaluate_fitness(self, position: np.ndarray) -> float:
        """Evaluate fitness of a position (parameter configuration)"""
        # Create a copy of the model
        temp_model = copy.deepcopy(self.model)
        self.vector_to_params(position, temp_model)
        
        # Calculate fitness
        fitness = self.fitness_fn(temp_model)
        return fitness
    
    @abstractmethod
    def optimize(self) -> Tuple[nn.Module, float]:
        """
        Run optimization
        
        Returns:
            Optimized model and best fitness
        """
        pass


class ParticleSwarmOptimizer(BioOptimizer):
    """
    Particle Swarm Optimization (PSO) for neural network training
    """
    
    def __init__(self, 
                 model: nn.Module,
                 fitness_fn: Callable,
                 config: BioOptimConfig = None):
        super().__init__(model, fitness_fn, config)
        
        self.population_size = self.config.pso_population_size
        self.w = self.config.pso_inertia_weight  # Inertia weight
        self.c1 = self.config.pso_cognitive_coeff  # Cognitive coefficient
        self.c2 = self.config.pso_social_coeff  # Social coefficient
        self.max_iterations = self.config.pso_max_iterations
        
        # Initialize particles
        self.particles = self._initialize_particles()
        self.velocities = self._initialize_velocities()
        self.personal_best_positions = self.particles.copy()
        self.personal_best_fitness = np.full(self.population_size, float('inf'))
        self.global_best_position = None
        self.global_best_fitness = float('inf')
    
    def _initialize_particles(self) -> np.ndarray:
        """Initialize particle positions"""
        # Start with current model parameters + random variations
        base_params = self.params_to_vector(self.model)
        particles = np.zeros((self.population_size, self.total_params))
        
        for i in range(self.population_size):
            if i == 0:
                # First particle is the current model
                particles[i] = base_params
            else:
                # Add random noise to create variation
                noise = np.random.randn(self.total_params) * 0.1
                particles[i] = base_params + noise
        
        return particles
    
    def _initialize_velocities(self) -> np.ndarray:
        """Initialize particle velocities"""
        return np.random.randn(self.population_size, self.total_params) * 0.01
    
    def _update_inertia_weight(self, iteration: int) -> float:
        """Linearly decreasing inertia weight"""
        w_max = 0.9
        w_min = 0.4
        return w_max - (w_max - w_min) * iteration / self.max_iterations
    
    def optimize(self) -> Tuple[nn.Module, float]:
        """Run PSO optimization"""
        print(f"Starting PSO optimization with {self.population_size} particles...")
        
        for iteration in range(self.max_iterations):
            # Update inertia weight
            self.w = self._update_inertia_weight(iteration)
            
            # Evaluate fitness for all particles
            for i in range(self.population_size):
                fitness = self.evaluate_fitness(self.particles[i])
                
                # Update personal best
                if fitness < self.personal_best_fitness[i]:
                    self.personal_best_fitness[i] = fitness
                    self.personal_best_positions[i] = self.particles[i].copy()
                
                # Update global best
                if fitness < self.global_best_fitness:
                    self.global_best_fitness = fitness
                    self.global_best_position = self.particles[i].copy()
            
            # Update velocities and positions
            for i in range(self.population_size):
                r1, r2 = np.random.rand(2)
                
                # Velocity update
                cognitive = self.c1 * r1 * (self.personal_best_positions[i] - self.particles[i])
                social = self.c2 * r2 * (self.global_best_position - self.particles[i])
                
                self.velocities[i] = self.w * self.velocities[i] + cognitive + social
                
                # Velocity clamping
                v_max = 0.5
                self.velocities[i] = np.clip(self.velocities[i], -v_max, v_max)
                
                # Position update
                self.particles[i] = self.particles[i] + self.velocities[i]
            
            self.fitness_history.append(self.global_best_fitness)
            
            if iteration % 10 == 0:
                print(f"  Iteration {iteration}: Best Fitness = {self.global_best_fitness:.6f}")
        
        # Set best parameters to model
        self.vector_to_params(self.global_best_position, self.model)
        
        return self.model, self.global_best_fitness


class GeneticAlgorithmOptimizer(BioOptimizer):
    """
    Genetic Algorithm (GA) for neural network training
    """
    
    def __init__(self,
                 model: nn.Module,
                 fitness_fn: Callable,
                 config: BioOptimConfig = None):
        super().__init__(model, fitness_fn, config)
        
        self.population_size = self.config.ga_population_size
        self.mutation_rate = self.config.ga_mutation_rate
        self.crossover_rate = self.config.ga_crossover_rate
        self.elite_ratio = self.config.ga_elite_ratio
        self.max_generations = self.config.ga_max_generations
        
        # Initialize population
        self.population = self._initialize_population()
        self.fitness_values = np.zeros(self.population_size)
    
    def _initialize_population(self) -> np.ndarray:
        """Initialize genetic population"""
        base_params = self.params_to_vector(self.model)
        population = np.zeros((self.population_size, self.total_params))
        
        for i in range(self.population_size):
            if i == 0:
                population[i] = base_params
            else:
                noise = np.random.randn(self.total_params) * 0.1
                population[i] = base_params + noise
        
        return population
    
    def _selection(self) -> Tuple[np.ndarray, np.ndarray]:
        """Tournament selection"""
        tournament_size = 3
        idx1 = np.random.choice(self.population_size, tournament_size, replace=False)
        idx2 = np.random.choice(self.population_size, tournament_size, replace=False)
        
        parent1_idx = idx1[np.argmin(self.fitness_values[idx1])]
        parent2_idx = idx2[np.argmin(self.fitness_values[idx2])]
        
        return self.population[parent1_idx], self.population[parent2_idx]
    
    def _crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Uniform crossover"""
        if np.random.rand() > self.crossover_rate:
            return parent1.copy(), parent2.copy()
        
        mask = np.random.rand(self.total_params) > 0.5
        child1 = np.where(mask, parent1, parent2)
        child2 = np.where(mask, parent2, parent1)
        
        return child1, child2
    
    def _mutation(self, individual: np.ndarray) -> np.ndarray:
        """Gaussian mutation"""
        mutation_mask = np.random.rand(self.total_params) < self.mutation_rate
        mutation = np.random.randn(self.total_params) * 0.1
        individual = individual + mutation_mask * mutation
        return individual
    
    def optimize(self) -> Tuple[nn.Module, float]:
        """Run genetic algorithm optimization"""
        print(f"Starting GA optimization with {self.population_size} individuals...")
        
        for generation in range(self.max_generations):
            # Evaluate fitness
            for i in range(self.population_size):
                self.fitness_values[i] = self.evaluate_fitness(self.population[i])
            
            # Track best
            best_idx = np.argmin(self.fitness_values)
            current_best = self.fitness_values[best_idx]
            
            if current_best < self.best_fitness:
                self.best_fitness = current_best
                self.best_position = self.population[best_idx].copy()
            
            self.fitness_history.append(self.best_fitness)
            
            # Create new population
            new_population = np.zeros_like(self.population)
            
            # Elitism: keep top individuals
            num_elite = int(self.population_size * self.elite_ratio)
            elite_indices = np.argsort(self.fitness_values)[:num_elite]
            new_population[:num_elite] = self.population[elite_indices]
            
            # Generate offspring
            for i in range(num_elite, self.population_size, 2):
                parent1, parent2 = self._selection()
                child1, child2 = self._crossover(parent1, parent2)
                child1 = self._mutation(child1)
                child2 = self._mutation(child2)
                
                new_population[i] = child1
                if i + 1 < self.population_size:
                    new_population[i + 1] = child2
            
            self.population = new_population
            
            if generation % 10 == 0:
                print(f"  Generation {generation}: Best Fitness = {self.best_fitness:.6f}")
        
        # Set best parameters to model
        self.vector_to_params(self.best_position, self.model)
        
        return self.model, self.best_fitness


class WhaleOptimizer(BioOptimizer):
    """
    Whale Optimization Algorithm (WOA) for neural network training
    Inspired by humpback whale bubble-net hunting strategy
    """
    
    def __init__(self,
                 model: nn.Module,
                 fitness_fn: Callable,
                 config: BioOptimConfig = None):
        super().__init__(model, fitness_fn, config)
        
        self.population_size = self.config.woa_population_size
        self.max_iterations = self.config.woa_max_iterations
        self.a_linear = self.config.woa_a_linear_coeff
        self.b_spiral = self.config.woa_spiral_coeff
        
        # Initialize whales
        self.whales = self._initialize_whales()
        self.best_whale = None
    
    def _initialize_whales(self) -> np.ndarray:
        """Initialize whale positions"""
        base_params = self.params_to_vector(self.model)
        whales = np.zeros((self.population_size, self.total_params))
        
        for i in range(self.population_size):
            if i == 0:
                whales[i] = base_params
            else:
                noise = np.random.randn(self.total_params) * 0.1
                whales[i] = base_params + noise
        
        return whales
    
    def optimize(self) -> Tuple[nn.Module, float]:
        """Run Whale Optimization Algorithm"""
        print(f"Starting WOA optimization with {self.population_size} whales...")
        
        # Initial evaluation
        for i in range(self.population_size):
            fitness = self.evaluate_fitness(self.whales[i])
            if fitness < self.best_fitness:
                self.best_fitness = fitness
                self.best_whale = self.whales[i].copy()
        
        for t in range(self.max_iterations):
            # Linearly decrease a from 2 to 0
            a = self.a_linear - t * (self.a_linear / self.max_iterations)
            
            for i in range(self.population_size):
                r = np.random.rand()
                A = 2 * a * r - a  # Coefficient vector
                C = 2 * np.random.rand()  # Coefficient vector
                l = np.random.uniform(-1, 1)  # Random number for spiral
                p = np.random.rand()  # Probability for mechanism selection
                
                if p < 0.5:
                    if np.abs(A).mean() < 1:
                        # Encircling prey (exploitation)
                        D = np.abs(C * self.best_whale - self.whales[i])
                        self.whales[i] = self.best_whale - A * D
                    else:
                        # Search for prey (exploration)
                        rand_idx = np.random.randint(self.population_size)
                        X_rand = self.whales[rand_idx]
                        D = np.abs(C * X_rand - self.whales[i])
                        self.whales[i] = X_rand - A * D
                else:
                    # Spiral bubble-net attacking
                    D = np.abs(self.best_whale - self.whales[i])
                    self.whales[i] = D * np.exp(self.b_spiral * l) * \
                                     np.cos(2 * np.pi * l) + self.best_whale
            
            # Evaluate and update best
            for i in range(self.population_size):
                fitness = self.evaluate_fitness(self.whales[i])
                if fitness < self.best_fitness:
                    self.best_fitness = fitness
                    self.best_whale = self.whales[i].copy()
            
            self.fitness_history.append(self.best_fitness)
            
            if t % 10 == 0:
                print(f"  Iteration {t}: Best Fitness = {self.best_fitness:.6f}")
        
        # Set best parameters to model
        self.vector_to_params(self.best_whale, self.model)
        
        return self.model, self.best_fitness


class HybridBioOptimizer(BioOptimizer):
    """
    Hybrid Bio-Inspired Optimizer combining PSO, GA, and WOA
    Uses adaptive mechanism selection based on performance
    """
    
    def __init__(self,
                 model: nn.Module,
                 fitness_fn: Callable,
                 config: BioOptimConfig = None):
        super().__init__(model, fitness_fn, config)
        
        self.population_size = max(
            self.config.pso_population_size,
            self.config.ga_population_size,
            self.config.woa_population_size
        )
        self.max_iterations = 100
        
        # Initialize population
        self.population = self._initialize_population()
        self.fitness_values = np.zeros(self.population_size)
        
        # PSO components
        self.velocities = np.random.randn(self.population_size, self.total_params) * 0.01
        self.personal_best_positions = self.population.copy()
        self.personal_best_fitness = np.full(self.population_size, float('inf'))
        
        # Adaptive weights for each strategy
        self.strategy_weights = {'pso': 1/3, 'ga': 1/3, 'woa': 1/3}
        self.strategy_performance = {'pso': [], 'ga': [], 'woa': []}
    
    def _initialize_population(self) -> np.ndarray:
        """Initialize hybrid population"""
        base_params = self.params_to_vector(self.model)
        population = np.zeros((self.population_size, self.total_params))
        
        for i in range(self.population_size):
            if i == 0:
                population[i] = base_params
            else:
                noise = np.random.randn(self.total_params) * 0.1
                population[i] = base_params + noise
        
        return population
    
    def _select_strategy(self) -> str:
        """Select optimization strategy based on adaptive weights"""
        strategies = list(self.strategy_weights.keys())
        weights = list(self.strategy_weights.values())
        return np.random.choice(strategies, p=weights)
    
    def _update_strategy_weights(self):
        """Update strategy weights based on recent performance"""
        window_size = 10
        total_improvement = 0
        improvements = {}
        
        for strategy, perf_history in self.strategy_performance.items():
            if len(perf_history) >= window_size:
                recent = perf_history[-window_size:]
                improvement = max(0, recent[0] - recent[-1])
                improvements[strategy] = improvement + 0.1  # Add small baseline
                total_improvement += improvements[strategy]
        
        if total_improvement > 0:
            for strategy in self.strategy_weights:
                if strategy in improvements:
                    self.strategy_weights[strategy] = improvements[strategy] / total_improvement
    
    def _pso_update(self, idx: int, w: float = 0.7, c1: float = 1.5, c2: float = 1.5):
        """PSO update for a single individual"""
        r1, r2 = np.random.rand(2)
        
        cognitive = c1 * r1 * (self.personal_best_positions[idx] - self.population[idx])
        social = c2 * r2 * (self.best_position - self.population[idx])
        
        self.velocities[idx] = w * self.velocities[idx] + cognitive + social
        self.velocities[idx] = np.clip(self.velocities[idx], -0.5, 0.5)
        
        self.population[idx] = self.population[idx] + self.velocities[idx]
    
    def _ga_update(self, idx: int):
        """GA update: crossover and mutation"""
        # Tournament selection for another parent
        tournament_size = 3
        tournament_idx = np.random.choice(self.population_size, tournament_size, replace=False)
        parent2_idx = tournament_idx[np.argmin(self.fitness_values[tournament_idx])]
        
        # Crossover
        mask = np.random.rand(self.total_params) > 0.5
        child = np.where(mask, self.population[idx], self.population[parent2_idx])
        
        # Mutation
        mutation_mask = np.random.rand(self.total_params) < self.config.ga_mutation_rate
        mutation = np.random.randn(self.total_params) * 0.1
        child = child + mutation_mask * mutation
        
        self.population[idx] = child
    
    def _woa_update(self, idx: int, t: int):
        """WOA update for a single individual"""
        a = 2 - t * (2 / self.max_iterations)
        r = np.random.rand()
        A = 2 * a * r - a
        C = 2 * np.random.rand()
        l = np.random.uniform(-1, 1)
        p = np.random.rand()
        
        if p < 0.5:
            if np.abs(A).mean() < 1:
                D = np.abs(C * self.best_position - self.population[idx])
                self.population[idx] = self.best_position - A * D
            else:
                rand_idx = np.random.randint(self.population_size)
                D = np.abs(C * self.population[rand_idx] - self.population[idx])
                self.population[idx] = self.population[rand_idx] - A * D
        else:
            D = np.abs(self.best_position - self.population[idx])
            self.population[idx] = D * np.exp(1 * l) * np.cos(2 * np.pi * l) + self.best_position
    
    def optimize(self) -> Tuple[nn.Module, float]:
        """Run hybrid optimization"""
        print(f"Starting Hybrid Bio-Inspired Optimization...")
        
        for t in range(self.max_iterations):
            # Evaluate all individuals
            for i in range(self.population_size):
                self.fitness_values[i] = self.evaluate_fitness(self.population[i])
                
                # Update personal best
                if self.fitness_values[i] < self.personal_best_fitness[i]:
                    self.personal_best_fitness[i] = self.fitness_values[i]
                    self.personal_best_positions[i] = self.population[i].copy()
                
                # Update global best
                if self.fitness_values[i] < self.best_fitness:
                    self.best_fitness = self.fitness_values[i]
                    self.best_position = self.population[i].copy()
            
            # Update each individual using selected strategy
            for i in range(self.population_size):
                strategy = self._select_strategy()
                
                pre_fitness = self.fitness_values[i]
                
                if strategy == 'pso':
                    w = 0.9 - t * (0.5 / self.max_iterations)
                    self._pso_update(i, w)
                elif strategy == 'ga':
                    self._ga_update(i)
                elif strategy == 'woa':
                    self._woa_update(i, t)
                
                # Evaluate new fitness
                new_fitness = self.evaluate_fitness(self.population[i])
                self.strategy_performance[strategy].append(new_fitness)
            
            # Update strategy weights
            self._update_strategy_weights()
            
            self.fitness_history.append(self.best_fitness)
            
            if t % 10 == 0:
                print(f"  Iteration {t}: Best Fitness = {self.best_fitness:.6f}")
                print(f"    Strategy weights: {self.strategy_weights}")
        
        # Set best parameters to model
        self.vector_to_params(self.best_position, self.model)
        
        return self.model, self.best_fitness


class BioInspiredLearningRateScheduler:
    """
    Bio-inspired learning rate scheduler
    Uses PSO principles to adapt learning rate during training
    """
    
    def __init__(self, 
                 optimizer: torch.optim.Optimizer,
                 base_lr: float = 0.001,
                 min_lr: float = 1e-6,
                 max_lr: float = 0.1,
                 population_size: int = 5,
                 adaptation_rate: float = 0.1):
        self.optimizer = optimizer
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.max_lr = max_lr
        self.population_size = population_size
        self.adaptation_rate = adaptation_rate
        
        # Initialize learning rate "particles"
        self.lr_particles = np.random.uniform(min_lr, max_lr, population_size)
        self.lr_velocities = np.zeros(population_size)
        self.lr_best_personal = self.lr_particles.copy()
        self.lr_best_fitness = np.full(population_size, float('inf'))
        self.global_best_lr = base_lr
        self.global_best_fitness = float('inf')
        
        self.current_lr_idx = 0
    
    def step(self, loss: float):
        """Update learning rate based on loss"""
        # Update fitness for current learning rate
        if loss < self.lr_best_fitness[self.current_lr_idx]:
            self.lr_best_fitness[self.current_lr_idx] = loss
            self.lr_best_personal[self.current_lr_idx] = self.lr_particles[self.current_lr_idx]
        
        if loss < self.global_best_fitness:
            self.global_best_fitness = loss
            self.global_best_lr = self.lr_particles[self.current_lr_idx]
        
        # Update learning rate particles using PSO
        w = 0.5
        c1, c2 = 1.0, 1.0
        r1, r2 = np.random.rand(2)
        
        cognitive = c1 * r1 * (self.lr_best_personal[self.current_lr_idx] - 
                               self.lr_particles[self.current_lr_idx])
        social = c2 * r2 * (self.global_best_lr - self.lr_particles[self.current_lr_idx])
        
        self.lr_velocities[self.current_lr_idx] = (
            w * self.lr_velocities[self.current_lr_idx] + cognitive + social
        )
        
        self.lr_particles[self.current_lr_idx] = np.clip(
            self.lr_particles[self.current_lr_idx] + self.lr_velocities[self.current_lr_idx],
            self.min_lr, self.max_lr
        )
        
        # Move to next particle
        self.current_lr_idx = (self.current_lr_idx + 1) % self.population_size
        
        # Set optimizer learning rate
        new_lr = self.lr_particles[self.current_lr_idx]
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = new_lr
        
        return new_lr
    
    def get_lr(self) -> float:
        """Get current learning rate"""
        return self.optimizer.param_groups[0]['lr']


def create_bio_optimizer(model: nn.Module,
                         fitness_fn: Callable,
                         optimizer_type: str = 'hybrid',
                         config: BioOptimConfig = None) -> BioOptimizer:
    """
    Factory function to create bio-inspired optimizer
    
    Args:
        model: Neural network model
        fitness_fn: Fitness function
        optimizer_type: 'pso', 'ga', 'woa', or 'hybrid'
        config: Optimization configuration
        
    Returns:
        Bio-inspired optimizer instance
    """
    config = config or BioOptimConfig()
    
    optimizers = {
        'pso': ParticleSwarmOptimizer,
        'ga': GeneticAlgorithmOptimizer,
        'woa': WhaleOptimizer,
        'hybrid': HybridBioOptimizer
    }
    
    if optimizer_type not in optimizers:
        raise ValueError(f"Unknown optimizer type: {optimizer_type}")
    
    return optimizers[optimizer_type](model, fitness_fn, config)


if __name__ == "__main__":
    # Test bio-inspired optimizers
    print("Testing Bio-Inspired Optimizers...")
    
    # Create a simple test model
    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(10, 2)
        
        def forward(self, x):
            return self.fc(x)
    
    model = SimpleModel()
    
    # Simple fitness function (just for testing)
    def dummy_fitness(model):
        # Simulate fitness as sum of squared weights
        return sum((p ** 2).sum().item() for p in model.parameters())
    
    # Test PSO
    print("\n1. Testing PSO...")
    config = BioOptimConfig()
    config.pso_max_iterations = 20
    config.pso_population_size = 10
    
    pso = ParticleSwarmOptimizer(SimpleModel(), dummy_fitness, config)
    optimized_model, best_fitness = pso.optimize()
    print(f"   Final best fitness: {best_fitness:.6f}")
    
    # Test GA
    print("\n2. Testing GA...")
    config.ga_max_generations = 20
    config.ga_population_size = 10
    
    ga = GeneticAlgorithmOptimizer(SimpleModel(), dummy_fitness, config)
    optimized_model, best_fitness = ga.optimize()
    print(f"   Final best fitness: {best_fitness:.6f}")
    
    # Test WOA
    print("\n3. Testing WOA...")
    config.woa_max_iterations = 20
    config.woa_population_size = 10
    
    woa = WhaleOptimizer(SimpleModel(), dummy_fitness, config)
    optimized_model, best_fitness = woa.optimize()
    print(f"   Final best fitness: {best_fitness:.6f}")
    
    # Test Hybrid
    print("\n4. Testing Hybrid Optimizer...")
    hybrid = HybridBioOptimizer(SimpleModel(), dummy_fitness, config)
    hybrid.max_iterations = 20
    optimized_model, best_fitness = hybrid.optimize()
    print(f"   Final best fitness: {best_fitness:.6f}")
    
    print("\nAll bio-inspired optimizers tested successfully!")
