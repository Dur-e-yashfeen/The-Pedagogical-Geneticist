"""
Utility functions for the Pedagogical Genetic Agent.
Provides helper functions for file operations, data processing, and metrics.
"""

import json
import csv
import random
import logging
from typing import Dict, Any, List, Optional, Union
from datetime import datetime
from pathlib import Path
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class FileManager:
    """Handles file operations for saving/loading data."""
    
    @staticmethod
    def save_json(data: Dict[str, Any], filename: str, indent: int = 2):
        """
        Save data to a JSON file.
        
        Args:
            data: Data to save
            filename: Output filename
            indent: JSON indentation
        """
        # Create directory if it doesn't exist
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        
        with open(filename, 'w') as f:
            json.dump(data, f, indent=indent)
        print(f"Saved data to {filename}")
    
    @staticmethod
    def load_json(filename: str) -> Dict[str, Any]:
        """
        Load data from a JSON file.
        
        Args:
            filename: Input filename
            
        Returns:
            Loaded data
        """
        with open(filename, 'r') as f:
            return json.load(f)
    
    @staticmethod
    def save_csv(data: List[Dict[str, Any]], filename: str):
        """
        Save data to a CSV file.
        
        Args:
            data: List of dictionaries
            filename: Output filename
        """
        if not data:
            print("No data to save")
            return
        
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        
        fieldnames = data[0].keys()
        with open(filename, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(data)
        
        print(f"Saved data to {filename}")
    
    @staticmethod
    def load_csv(filename: str) -> List[Dict[str, Any]]:
        """
        Load data from a CSV file.
        
        Args:
            filename: Input filename
            
        Returns:
            List of dictionaries
        """
        data = []
        with open(filename, 'r', newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                data.append(row)
        return data


class MetricsCalculator:
    """Calculates various metrics for analysis."""
    
    @staticmethod
    def calculate_convergence_speed(generation_history: List[Dict]) -> float:
        """
        Calculate how quickly the algorithm converged.
        
        Args:
            generation_history: List of generation metrics
            
        Returns:
            Convergence speed (0-1, where 1 is fastest)
        """
        if len(generation_history) < 2:
            return 0.0
        
        fitness_values = [g.get("best_fitness", 0) for g in generation_history]
        
        # Calculate when fitness plateaued
        plateau_threshold = 0.01
        
        for i in range(1, len(fitness_values)):
            if abs(fitness_values[i] - fitness_values[i-1]) < plateau_threshold:
                return i / len(fitness_values)
        
        return 1.0
    
    @staticmethod
    def calculate_diversity(population: List[Dict[str, Any]]) -> float:
        """
        Calculate diversity of strategy parameters.
        
        Args:
            population: List of strategy parameter dictionaries
            
        Returns:
            Diversity score
        """
        if len(population) < 2:
            return 0.0
        
        param_keys = list(population[0].keys())
        total_diversity = 0.0
        count = 0
        
        for key in param_keys:
            values = [p.get(key) for p in population if key in p]
            if len(values) < 2:
                continue
            
            if isinstance(values[0], (int, float)):
                # For numeric values, calculate normalized standard deviation
                mean = sum(values) / len(values)
                variance = sum((v - mean) ** 2 for v in values) / len(values)
                std_dev = variance ** 0.5
                max_val = max(values)
                min_val = min(values)
                range_val = max_val - min_val
                if range_val > 0:
                    total_diversity += std_dev / range_val
                count += 1
            
            elif isinstance(values[0], str):
                # For categorical, calculate entropy
                unique_values = set(values)
                probabilities = [values.count(v) / len(values) for v in unique_values]
                entropy = -sum(p * (p ** 0.5) for p in probabilities)
                total_diversity += entropy
                count += 1
            
            elif isinstance(values[0], bool):
                # For boolean, calculate ratio
                true_count = sum(1 for v in values if v)
                ratio = true_count / len(values)
                diversity = 1 - abs(ratio - 0.5) * 2
                total_diversity += diversity
                count += 1
        
        return total_diversity / count if count > 0 else 0.0
    
    @staticmethod
    def calculate_improvement_rate(generation_history: List[Dict]) -> float:
        """
        Calculate the rate of improvement over generations.
        
        Args:
            generation_history: List of generation metrics
            
        Returns:
            Improvement rate
        """
        if len(generation_history) < 2:
            return 0.0
        
        best_values = [g.get("best_fitness", 0) for g in generation_history]
        
        if best_values[0] == 0:
            return 0.0
        
        return (best_values[-1] - best_values[0]) / best_values[0]
    
    @staticmethod
    def calculate_efficiency_score(
        best_fitness: float,
        generations_used: int,
        max_generations: int
    ) -> float:
        """
        Calculate overall efficiency score.
        
        Args:
            best_fitness: Best fitness achieved
            generations_used: Number of generations used
            max_generations: Maximum generations allowed
            
        Returns:
            Efficiency score
        """
        if max_generations == 0:
            return 0.0
        
        efficiency = (best_fitness * generations_used) / max_generations
        return min(efficiency, 1.0)


class Logger:
    """Simple logging utility."""
    
    def __init__(self, name: str = "pedagogical_geneticist"):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.INFO)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)
        
        # File handler
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        file_handler = logging.FileHandler(log_dir / f"{name}_{datetime.now():%Y%m%d_%H%M%S}.log")
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)
    
    def info(self, message: str):
        """Log info message."""
        self.logger.info(message)
    
    def warning(self, message: str):
        """Log warning message."""
        self.logger.warning(message)
    
    def error(self, message: str):
        """Log error message."""
        self.logger.error(message)
    
    def debug(self, message: str):
        """Log debug message."""
        self.logger.debug(message)


def generate_experiment_id() -> str:
    """Generate a unique experiment ID."""
    return f"exp_{datetime.now():%Y%m%d_%H%M%S}_{random.randint(1000, 9999)}"


def format_duration(seconds: float) -> str:
    """Format duration in seconds to a human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds // 60
        seconds_left = seconds % 60
        return f"{int(minutes)}m {int(seconds_left)}s"
    else:
        hours = seconds // 3600
        minutes = (seconds % 3600) // 60
        return f"{int(hours)}h {int(minutes)}m"


def main():
    """Test the utility functions."""
    print("Testing Utilities...")
    print("-" * 50)
    
    # Test FileManager
    test_data = {"test": "data", "value": 42}
    FileManager.save_json(test_data, "test_output.json")
    loaded = FileManager.load_json("test_output.json")
    print(f"FileManager test: {loaded}")
    
    # Test MetricsCalculator
    test_history = [
        {"generation": i, "best_fitness": 0.5 + i * 0.04}
        for i in range(20)
    ]
    convergence = MetricsCalculator.calculate_convergence_speed(test_history)
    print(f"Convergence speed: {convergence:.3f}")
    
    # Test Logger
    logger = Logger("test")
    logger.info("Test log message")
    logger.warning("Test warning")
    
    # Test other functions
    exp_id = generate_experiment_id()
    print(f"Experiment ID: {exp_id}")
    
    duration = format_duration(3661)
    print(f"Formatted duration: {duration}")
    
    print("\nUtilities test complete!")


if __name__ == "__main__":
    main()