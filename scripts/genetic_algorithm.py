"""
Genetic Algorithm for Pedagogical Strategy Optimization
This module implements the core genetic algorithm for evolving teaching strategies.
"""

import random
import json
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, field
import argparse
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

@dataclass
class TeachingStrategy:
    """Represents a single teaching strategy with its parameters."""
    
    parameters: Dict[str, Any] = field(default_factory=dict)
    fitness: float = 0.0
    student_scores: List[float] = field(default_factory=list)
    generation: int = 0
    
    def mutate(self, mutation_rate: float = 0.1):
        """Randomly mutate strategy parameters."""
        for key in list(self.parameters.keys()):
            if random.random() < mutation_rate:
                value = self.parameters[key]
                
                if isinstance(value, float):
                    # Add Gaussian noise for floating point values
                    self.parameters[key] = value + random.gauss(0, 0.1)
                    # Ensure value stays within reasonable bounds
                    if key == "pace":
                        self.parameters[key] = max(0.3, min(2.5, self.parameters[key]))
                    elif key == "analogy_intensity":
                        self.parameters[key] = max(0.0, min(1.0, self.parameters[key]))
                    elif key == "feedback_frequency":
                        self.parameters[key] = max(0.0, min(1.0, self.parameters[key]))
                
                elif isinstance(value, int):
                    # Random increment for integer values
                    self.parameters[key] += random.choice([-2, -1, 1, 2])
                    if key == "repetition_count":
                        self.parameters[key] = max(1, min(10, self.parameters[key]))
                    elif key == "interactive_questions":
                        self.parameters[key] = max(0, min(15, self.parameters[key]))
                
                elif isinstance(value, str):
                    # Rotate through strategy types
                    if key == "learning_style_focus":
                        styles = ["visual", "auditory", "kinesthetic", "reading/writing", "mixed"]
                        current_index = styles.index(value) if value in styles else 0
                        self.parameters[key] = styles[(current_index + random.choice([-1, 1])) % len(styles)]
                
                elif isinstance(value, bool):
                    # Flip boolean values
                    self.parameters[key] = not value
    
    def crossover(self, other: 'TeachingStrategy') -> 'TeachingStrategy':
        """Combine two strategies to create offspring."""
        child_params = {}
        
        for key in self.parameters:
            if random.random() < 0.5:
                child_params[key] = self.parameters[key]
            else:
                child_params[key] = other.parameters.get(key, self.parameters[key])
        
        return TeachingStrategy(
            parameters=child_params,
            generation=max(self.generation, other.generation) + 1
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert strategy to dictionary for serialization."""
        return {
            "parameters": self.parameters,
            "fitness": self.fitness,
            "generation": self.generation,
            "student_scores": self.student_scores
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TeachingStrategy':
        """Create a strategy from a dictionary."""
        strategy = cls(
            parameters=data.get("parameters", {}),
            generation=data.get("generation", 0)
        )
        strategy.fitness = data.get("fitness", 0.0)
        strategy.student_scores = data.get("student_scores", [])
        return strategy


class GeneticAlgorithm:
    """Main genetic algorithm orchestrator for evolving teaching strategies."""
    
    def __init__(
        self,
        population_size: int = 50,
        max_generations: int = 100,
        mutation_rate: float = 0.1,
        crossover_rate: float = 0.8,
        elitism_count: int = 2,
        tournament_size: int = 3
    ):
        self.population_size = population_size
        self.max_generations = max_generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elitism_count = elitism_count
        self.tournament_size = tournament_size
        
        self.population: List[TeachingStrategy] = []
        self.best_strategy: Optional[TeachingStrategy] = None
        self.generation_history: List[Dict[str, Any]] = []
        self.current_generation = 0
    
    def initialize_population(self):
        """Create initial population of random teaching strategies."""
        self.population = []
        
        # Predefined strategy archetypes for diversity
        archetypes = [
            {"learning_style_focus": "visual", "pace": 1.0, "repetition_count": 3, 
             "use_examples": True, "analogy_intensity": 0.5, "interactive_questions": 5, 
             "feedback_frequency": 0.5},
            {"learning_style_focus": "auditory", "pace": 0.8, "repetition_count": 4, 
             "use_examples": False, "analogy_intensity": 0.7, "interactive_questions": 3, 
             "feedback_frequency": 0.3},
            {"learning_style_focus": "kinesthetic", "pace": 1.2, "repetition_count": 2, 
             "use_examples": True, "analogy_intensity": 0.3, "interactive_questions": 8, 
             "feedback_frequency": 0.7},
            {"learning_style_focus": "reading/writing", "pace": 0.9, "repetition_count": 5, 
             "use_examples": True, "analogy_intensity": 0.4, "interactive_questions": 4, 
             "feedback_frequency": 0.4},
            {"learning_style_focus": "mixed", "pace": 1.0, "repetition_count": 3, 
             "use_examples": True, "analogy_intensity": 0.5, "interactive_questions": 5, 
             "feedback_frequency": 0.5}
        ]
        
        # Add archetypes to population
        for archetype in archetypes[:self.population_size // 2]:
            self.population.append(TeachingStrategy(parameters=archetype.copy()))
        
        # Fill remaining population with random strategies
        while len(self.population) < self.population_size:
            self.population.append(TeachingStrategy(
                parameters=self._generate_random_strategy()
            ))
    
    def _generate_random_strategy(self) -> Dict[str, Any]:
        """Generate a random teaching strategy."""
        return {
            "learning_style_focus": random.choice([
                "visual", "auditory", "kinesthetic", "reading/writing", "mixed"
            ]),
            "pace": round(random.uniform(0.3, 2.5), 2),
            "repetition_count": random.randint(1, 8),
            "use_examples": random.choice([True, False]),
            "analogy_intensity": round(random.uniform(0.0, 1.0), 2),
            "interactive_questions": random.randint(0, 12),
            "feedback_frequency": round(random.uniform(0.0, 1.0), 2)
        }
    
    def evaluate_fitness(self, fitness_function: callable, student_models: List[Dict[str, Any]]):
        """
        Evaluate fitness of each strategy using the provided function.
        
        Args:
            fitness_function: Function that takes (strategy_params, student_models) and returns a score
            student_models: List of student profiles to evaluate against
        """
        for strategy in self.population:
            try:
                fitness_score = fitness_function(strategy.parameters, student_models)
                strategy.fitness = fitness_score
            except Exception as e:
                print(f"Error evaluating strategy: {e}")
                strategy.fitness = 0.0
    
    def select_parents(self) -> List[TeachingStrategy]:
        """Select top-performing strategies to be parents using tournament selection."""
        # Ensure we have enough population
        if len(self.population) < self.tournament_size:
            return random.sample(self.population, min(2, len(self.population)))
        
        # Tournament selection for first parent
        tournament_1 = random.sample(self.population, self.tournament_size)
        parent_1 = max(tournament_1, key=lambda x: x.fitness)
        
        # Tournament selection for second parent (with replacement)
        tournament_2 = random.sample(self.population, self.tournament_size)
        parent_2 = max(tournament_2, key=lambda x: x.fitness)
        
        return [parent_1, parent_2]
    
    def evolve(self, fitness_function: callable, student_models: List[Dict[str, Any]]) -> TeachingStrategy:
        """
        Run the complete evolutionary process.
        
        Returns:
            The best teaching strategy found
        """
        print(f"Starting genetic algorithm with {self.population_size} strategies...")
        print(f"Max generations: {self.max_generations}")
        print(f"Mutation rate: {self.mutation_rate}")
        print(f"Crossover rate: {self.crossover_rate}")
        print("-" * 50)
        
        # Initialize population
        self.initialize_population()
        
        for generation in range(self.max_generations):
            self.current_generation = generation
            
            # 1. Evaluate fitness
            self.evaluate_fitness(fitness_function, student_models)
            
            # 2. Track best strategy
            current_best = max(self.population, key=lambda x: x.fitness)
            if self.best_strategy is None or current_best.fitness > self.best_strategy.fitness:
                self.best_strategy = TeachingStrategy(
                    parameters=current_best.parameters.copy(),
                    fitness=current_best.fitness,
                    generation=generation
                )
            
            # 3. Record generation metrics
            avg_fitness = sum(s.fitness for s in self.population) / len(self.population)
            metrics = {
                "generation": generation,
                "best_fitness": current_best.fitness,
                "avg_fitness": avg_fitness,
                "population_diversity": self._calculate_diversity()
            }
            self.generation_history.append(metrics)
            
            # Print progress
            if generation % 10 == 0:
                print(f"Gen {generation:3d}: Best={current_best.fitness:.4f}, Avg={avg_fitness:.4f}")
            
            # 4. Create new population through selection, crossover, mutation
            
            # Elitism: Keep the best strategies
            sorted_population = sorted(self.population, key=lambda x: x.fitness, reverse=True)
            new_population = sorted_population[:self.elitism_count]
            
            # Fill rest with offspring
            while len(new_population) < self.population_size:
                parents = self.select_parents()
                
                if random.random() < self.crossover_rate:
                    child = parents[0].crossover(parents[1])
                else:
                    child = random.choice(parents)
                
                child.mutate(self.mutation_rate)
                new_population.append(child)
            
            self.population = new_population
        
        # Final evaluation
        self.evaluate_fitness(fitness_function, student_models)
        
        # Return best strategy found
        if self.best_strategy is None:
            self.best_strategy = max(self.population, key=lambda x: x.fitness)
        
        print("-" * 50)
        print(f"Evolution complete!")
        print(f"Best strategy fitness: {self.best_strategy.fitness:.4f}")
        print(f"Best strategy parameters:")
        for key, value in self.best_strategy.parameters.items():
            print(f"  {key}: {value}")
        
        return self.best_strategy
    
    def _calculate_diversity(self) -> float:
        """Calculate diversity of the current population."""
        if len(self.population) < 2:
            return 0.0
        
        # Calculate average pairwise distance
        total_distance = 0.0
        count = 0
        
        for i in range(len(self.population)):
            for j in range(i + 1, len(self.population)):
                distance = self._strategy_distance(
                    self.population[i].parameters,
                    self.population[j].parameters
                )
                total_distance += distance
                count += 1
        
        if count == 0:
            return 0.0
        
        return total_distance / count
    
    def _strategy_distance(self, params1: Dict[str, Any], params2: Dict[str, Any]) -> float:
        """Calculate distance between two strategies."""
        distance = 0.0
        shared_keys = set(params1.keys()) & set(params2.keys())
        
        for key in shared_keys:
            val1 = params1[key]
            val2 = params2[key]
            
            if isinstance(val1, (int, float)):
                if isinstance(val1, (int, float)) and isinstance(val2, (int, float)):
                    distance += abs(val1 - val2) / (max(abs(val1), abs(val2), 1.0))
            elif isinstance(val1, str) and isinstance(val2, str):
                distance += 1.0 if val1 != val2 else 0.0
            elif isinstance(val1, bool) and isinstance(val2, bool):
                distance += 1.0 if val1 != val2 else 0.0
        
        return distance
    
    def save_results(self, filename: str = "evolution_results.json"):
        """Save evolution results to a JSON file."""
        results = {
            "best_strategy": self.best_strategy.to_dict() if self.best_strategy else None,
            "generation_history": self.generation_history,
            "population_size": self.population_size,
            "max_generations": self.max_generations,
            "mutation_rate": self.mutation_rate,
            "crossover_rate": self.crossover_rate
        }
        
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Results saved to {filename}")


# Simple fitness function for testing
def simple_fitness_function(strategy_params: Dict[str, Any], student_models: List[Dict[str, Any]]) -> float:
    """
    A simple fitness function for testing the genetic algorithm.
    
    In a real implementation, this would evaluate the strategy against actual student models.
    """
    # Base score from strategy parameters
    score = 0.5
    
    # Favor moderate pace
    pace = strategy_params.get("pace", 1.0)
    score += 0.1 * (1 - abs(pace - 1.0) / 1.5)
    
    # Favor moderate repetition
    repetition = strategy_params.get("repetition_count", 3)
    score += 0.1 * (1 - abs(repetition - 3) / 7)
    
    # Prefer using examples
    if strategy_params.get("use_examples", True):
        score += 0.1
    
    # Favor moderate interactive questions
    interactive = strategy_params.get("interactive_questions", 5)
    score += 0.05 * (1 - abs(interactive - 5) / 12)
    
    # Add some noise for realistic variation
    score += random.uniform(-0.05, 0.05)
    
    return max(0.0, min(1.0, score))


def create_test_students() -> List[Dict[str, Any]]:
    """Create test student models for fitness evaluation."""
    return [
        {
            "id": "student_001",
            "learning_style": "visual",
            "knowledge_level": 0.3,
            "learning_rate": 0.4,
            "motivation_level": 0.7
        },
        {
            "id": "student_002",
            "learning_style": "auditory",
            "knowledge_level": 0.6,
            "learning_rate": 0.3,
            "motivation_level": 0.5
        },
        {
            "id": "student_003",
            "learning_style": "kinesthetic",
            "knowledge_level": 0.2,
            "learning_rate": 0.5,
            "motivation_level": 0.9
        }
    ]


def main():
    """Main entry point for running the genetic algorithm."""
    parser = argparse.ArgumentParser(
        description="Pedagogical Genetic Algorithm - Evolve Teaching Strategies"
    )
    parser.add_argument(
        "--initialize", 
        action="store_true",
        help="Initialize the population with random strategies"
    )
    parser.add_argument(
        "--evolve", 
        action="store_true",
        help="Run the evolution process"
    )
    parser.add_argument(
        "--generations", 
        type=int, 
        default=100,
        help="Number of generations to evolve (default: 100)"
    )
    parser.add_argument(
        "--population", 
        type=int, 
        default=50,
        help="Population size (default: 50)"
    )
    parser.add_argument(
        "--verbose", 
        action="store_true",
        help="Print detailed output"
    )
    parser.add_argument(
        "--save", 
        action="store_true",
        help="Save results to JSON file"
    )
    
    args = parser.parse_args()
    
    # Create test student models
    student_models = create_test_students()
    
    if args.initialize:
        print("Initializing population...")
        ga = GeneticAlgorithm(
            population_size=args.population,
            max_generations=args.generations
        )
        ga.initialize_population()
        print(f"Created {len(ga.population)} strategies")
        print(f"Sample strategy: {ga.population[0].parameters}")
        return
    
    if args.evolve:
        print("Running evolution...")
        ga = GeneticAlgorithm(
            population_size=args.population,
            max_generations=args.generations,
            mutation_rate=0.1,
            crossover_rate=0.8
        )
        
        # Run evolution
        best_strategy = ga.evolve(
            fitness_function=simple_fitness_function,
            student_models=student_models
        )
        
        if args.save:
            ga.save_results()
        
        if args.verbose:
            print(f"\nDetailed Best Strategy:")
            print(f"  Fitness: {best_strategy.fitness:.4f}")
            print(f"  Parameters:")
            for key, value in best_strategy.parameters.items():
                print(f"    {key}: {value}")
            print(f"  Generation: {best_strategy.generation}")
        
        return
    
    # Default: Show help
    print("Please specify an action. Use --help for options.")
    print("Examples:")
    print("  python genetic_algorithm.py --initialize")
    print("  python genetic_algorithm.py --evolve --generations 100")
    print("  python genetic_algorithm.py --evolve --generations 100 --save")


if __name__ == "__main__":
    main()