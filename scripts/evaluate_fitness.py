"""
Fitness Evaluation Module for Pedagogical Genetic Agent
Evaluates how well teaching strategies perform against student models.
"""

import random
import numpy as np
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
import json
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Try to import student_simulator if available
try:
    from scripts.student_simulator import StudentSimulator, StudentProfile, LearningStyle
except ImportError:
    # Fallback if student_simulator doesn't exist yet
    from typing import Dict, Any, List
    from dataclasses import dataclass
    from enum import Enum
    
    class LearningStyle(Enum):
        VISUAL = "visual"
        AUDITORY = "auditory"
        KINESTHETIC = "kinesthetic"
        READING_WRITING = "reading/writing"
        MIXED = "mixed"
    
    @dataclass
    class StudentProfile:
        learning_style: LearningStyle
        knowledge_level: float
        learning_rate: float
        attention_span: float
        prior_knowledge: Dict[str, float]
        learning_preferences: Dict[str, float]
        motivation_level: float
        cognitive_load_limit: int


class FitnessEvaluator:
    """Evaluates fitness of teaching strategies against student models."""
    
    def __init__(self, student_models: List[Dict[str, Any]]):
        """
        Initialize the fitness evaluator.
        
        Args:
            student_models: List of student profiles to evaluate against
        """
        self.student_models = student_models
        self.evaluation_cache = {}
    
    def evaluate_strategy(
        self, 
        strategy: Dict[str, Any], 
        student_model: Dict[str, Any]
    ) -> float:
        """
        Evaluate a single strategy against a single student model.
        
        Args:
            strategy: Teaching strategy parameters
            student_model: Student profile to evaluate against
            
        Returns:
            Fitness score between 0 and 1
        """
        # Extract student characteristics
        student_knowledge = student_model.get("knowledge_level", 0.5)
        student_learning_style = student_model.get("learning_style", "mixed")
        student_learning_rate = student_model.get("learning_rate", 0.3)
        student_motivation = student_model.get("motivation_level", 0.5)
        
        # Extract strategy parameters
        strategy_focus = strategy.get("learning_style_focus", "mixed")
        pace = strategy.get("pace", 1.0)
        repetition = strategy.get("repetition_count", 3)
        use_examples = strategy.get("use_examples", True)
        analogies = strategy.get("analogy_intensity", 0.5)
        interactive = strategy.get("interactive_questions", 5)
        feedback = strategy.get("feedback_frequency", 0.5)
        
        # Calculate components
        style_match = self._calculate_style_match(strategy_focus, student_learning_style)
        pace_effect = self._calculate_pace_effect(pace, student_knowledge)
        repetition_effect = self._calculate_repetition_effect(repetition)
        examples_effect = 0.15 if use_examples else 0
        analogies_effect = analogies * 0.15
        interactive_effect = self._calculate_interactive_effect(interactive)
        feedback_effect = feedback * 0.15
        motivation_boost = student_motivation * 0.1
        
        # Calculate base learning rate
        base_learning = student_learning_rate * 0.3 + 0.1
        
        # Combine all effects
        total_learning = (
            base_learning +
            style_match * 0.25 +
            pace_effect +
            repetition_effect +
            examples_effect +
            analogies_effect +
            interactive_effect +
            feedback_effect +
            motivation_boost
        )
        
        # Normalize to [0, 1] range
        learning_outcome = min(max(total_learning, 0.0), 1.0)
        
        # Calculate efficiency penalty
        efficiency_penalty = self._calculate_efficiency_penalty(strategy)
        
        # Final fitness score
        fitness = learning_outcome - efficiency_penalty
        
        return max(fitness, 0.0)
    
    def _calculate_style_match(self, strategy_focus: str, student_style: str) -> float:
        """Calculate how well teaching style matches learning style."""
        if strategy_focus == "mixed" or student_style == "mixed":
            return 0.8
        if strategy_focus == student_style:
            return 1.0
        
        # Some styles are more compatible than others
        compatible_pairs = [
            ("visual", "reading/writing"),
            ("auditory", "kinesthetic")
        ]
        
        if (strategy_focus, student_style) in compatible_pairs:
            return 0.7
        if (student_style, strategy_focus) in compatible_pairs:
            return 0.7
        
        return 0.3
    
    def _calculate_pace_effect(self, pace: float, student_knowledge: float) -> float:
        """Calculate effect of teaching pace on learning."""
        # Students with lower knowledge benefit from slower pace
        if student_knowledge < 0.3:
            return 0.2 * (1 - min(pace, 1.0))
        # Advanced students prefer faster pace
        elif student_knowledge > 0.7:
            return 0.2 * min(pace / 1.5, 1.0)
        else:
            # Neutral, moderate pace best
            return 0.1 * (1 - abs(pace - 1.0) / 1.5)
    
    def _calculate_repetition_effect(self, repetition: int) -> float:
        """Calculate effect of repetition on learning."""
        # Optimal repetition is around 3-4 times
        if repetition <= 0:
            return 0.0
        if repetition <= 4:
            return repetition * 0.04
        else:
            # Diminishing returns after 4 repetitions
            return 0.16 + (repetition - 4) * 0.02
    
    def _calculate_interactive_effect(self, interactive: int) -> float:
        """Calculate effect of interactive questions on learning."""
        # Optimal interactive questions is around 5-7
        if interactive <= 0:
            return 0.0
        if interactive <= 7:
            return interactive * 0.02
        else:
            # Diminishing returns and cognitive overload after 7
            return 0.14 - (interactive - 7) * 0.005
    
    def _calculate_efficiency_penalty(self, strategy: Dict[str, Any]) -> float:
        """Calculate penalty for inefficient strategies."""
        penalty = 0.0
        
        # Penalty for too many repetitions (waste of time)
        repetition = strategy.get("repetition_count", 3)
        if repetition > 5:
            penalty += min((repetition - 5) * 0.02, 0.1)
        
        # Penalty for excessive interactive questions
        interactive = strategy.get("interactive_questions", 5)
        if interactive > 8:
            penalty += min((interactive - 8) * 0.01, 0.05)
        
        # Penalty for extreme pace
        pace = strategy.get("pace", 1.0)
        if pace < 0.3 or pace > 2.0:
            penalty += 0.05
        
        return penalty
    
    def evaluate_population(
        self, 
        strategies: List[Dict[str, Any]]
    ) -> List[float]:
        """
        Evaluate a population of strategies against all student models.
        
        Args:
            strategies: List of strategy parameter dictionaries
            
        Returns:
            List of fitness scores for each strategy
        """
        fitness_scores = []
        
        for strategy in strategies:
            # Evaluate against all student models
            total_score = 0.0
            for student in self.student_models:
                score = self.evaluate_strategy(strategy, student)
                total_score += score
            
            # Average across all students
            avg_score = total_score / len(self.student_models) if self.student_models else 0.0
            fitness_scores.append(avg_score)
        
        return fitness_scores


def create_fitness_function(student_models: List[Dict[str, Any]]) -> callable:
    """
    Create a fitness function that can be used with the genetic algorithm.
    
    Args:
        student_models: List of student profiles
        
    Returns:
        A fitness function that takes (strategy_params, student_models) and returns a score
    """
    evaluator = FitnessEvaluator(student_models)
    
    def fitness_function(strategy_params: Dict[str, Any], models: List[Dict[str, Any]]) -> float:
        """Fitness function compatible with genetic algorithm."""
        # Use the provided models or fall back to the ones in the evaluator
        models_to_use = models if models else evaluator.student_models
        
        if not models_to_use:
            return 0.0
        
        total_score = 0.0
        for student in models_to_use:
            score = evaluator.evaluate_strategy(strategy_params, student)
            total_score += score
        
        return total_score / len(models_to_use)
    
    return fitness_function


def create_diverse_student_models(num_students: int = 10) -> List[Dict[str, Any]]:
    """
    Create a diverse set of student models for testing.
    
    Args:
        num_students: Number of student models to create
        
    Returns:
        List of student model dictionaries
    """
    students = []
    
    learning_styles = ["visual", "auditory", "kinesthetic", "reading/writing", "mixed"]
    
    for i in range(num_students):
        student = {
            "id": f"student_{i+1:03d}",
            "learning_style": random.choice(learning_styles),
            "knowledge_level": random.uniform(0.1, 0.9),
            "learning_rate": random.uniform(0.2, 0.6),
            "motivation_level": random.uniform(0.3, 0.9),
            "attention_span": random.randint(5, 30),
            "cognitive_load": random.randint(3, 7)
        }
        students.append(student)
    
    return students


def main():
    """Test the fitness evaluator."""
    print("Testing Fitness Evaluator...")
    print("-" * 50)
    
    # Create test students
    students = create_diverse_student_models(5)
    print(f"Created {len(students)} student models")
    
    # Create fitness function
    fitness_fn = create_fitness_function(students)
    
    # Test a sample strategy
    test_strategy = {
        "learning_style_focus": "visual",
        "pace": 1.0,
        "repetition_count": 3,
        "use_examples": True,
        "analogy_intensity": 0.5,
        "interactive_questions": 5,
        "feedback_frequency": 0.5
    }
    
    score = fitness_fn(test_strategy, students)
    print(f"Sample strategy fitness score: {score:.4f}")
    
    # Test multiple strategies
    strategies = [
        {"learning_style_focus": "visual", "pace": 1.0, "repetition_count": 3, 
         "use_examples": True, "analogy_intensity": 0.5, "interactive_questions": 5, 
         "feedback_frequency": 0.5},
        {"learning_style_focus": "auditory", "pace": 0.8, "repetition_count": 4, 
         "use_examples": False, "analogy_intensity": 0.7, "interactive_questions": 3, 
         "feedback_frequency": 0.3},
        {"learning_style_focus": "kinesthetic", "pace": 1.2, "repetition_count": 2, 
         "use_examples": True, "analogy_intensity": 0.3, "interactive_questions": 8, 
         "feedback_frequency": 0.7}
    ]
    
    evaluator = FitnessEvaluator(students)
    scores = evaluator.evaluate_population(strategies)
    
    print("\nStrategy Scores:")
    for i, (strategy, score) in enumerate(zip(strategies, scores)):
        print(f"  Strategy {i+1}: {score:.4f} ({strategy['learning_style_focus']})")
    
    print("\nFitness evaluator test complete!")


if __name__ == "__main__":
    main()