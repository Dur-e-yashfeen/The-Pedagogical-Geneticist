"""
Student Simulator Module for Pedagogical Genetic Agent
Simulates diverse student behaviors and learning outcomes.
"""

import random
import numpy as np
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
from enum import Enum
import json
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class LearningStyle(Enum):
    """Learning style categories."""
    VISUAL = "visual"
    AUDITORY = "auditory"
    KINESTHETIC = "kinesthetic"
    READING_WRITING = "reading/writing"
    MIXED = "mixed"


@dataclass
class StudentProfile:
    """Represents a student's complete learning profile."""
    
    id: str
    learning_style: LearningStyle
    knowledge_level: float
    learning_rate: float
    attention_span: float
    motivation_level: float
    cognitive_load_limit: int
    prior_knowledge: Dict[str, float] = field(default_factory=dict)
    learning_preferences: Dict[str, float] = field(default_factory=dict)
    engagement_history: List[float] = field(default_factory=list)
    knowledge_history: List[float] = field(default_factory=list)
    
    def __post_init__(self):
        """Initialize default values if not provided."""
        if not self.prior_knowledge:
            self.prior_knowledge = {
                "fractions": random.uniform(0.1, 0.9),
                "decimals": random.uniform(0.1, 0.9),
                "percentages": random.uniform(0.1, 0.9),
            }
        
        if not self.learning_preferences:
            self.learning_preferences = {
                "visual": random.uniform(0.3, 1.0),
                "auditory": random.uniform(0.3, 1.0),
                "kinesthetic": random.uniform(0.3, 1.0),
            }
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert student profile to dictionary."""
        return {
            "id": self.id,
            "learning_style": self.learning_style.value if isinstance(self.learning_style, LearningStyle) else self.learning_style,
            "knowledge_level": self.knowledge_level,
            "learning_rate": self.learning_rate,
            "attention_span": self.attention_span,
            "motivation_level": self.motivation_level,
            "cognitive_load_limit": self.cognitive_load_limit,
            "prior_knowledge": self.prior_knowledge,
            "learning_preferences": self.learning_preferences,
            "engagement_history": self.engagement_history,
            "knowledge_history": self.knowledge_history
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'StudentProfile':
        """Create a student profile from a dictionary."""
        learning_style = data.get("learning_style", "mixed")
        if isinstance(learning_style, str):
            try:
                learning_style = LearningStyle(learning_style)
            except ValueError:
                learning_style = LearningStyle.MIXED
        
        return cls(
            id=data.get("id", "unknown"),
            learning_style=learning_style,
            knowledge_level=data.get("knowledge_level", 0.5),
            learning_rate=data.get("learning_rate", 0.3),
            attention_span=data.get("attention_span", 15),
            motivation_level=data.get("motivation_level", 0.5),
            cognitive_load_limit=data.get("cognitive_load_limit", 5),
            prior_knowledge=data.get("prior_knowledge", {}),
            learning_preferences=data.get("learning_preferences", {}),
            engagement_history=data.get("engagement_history", []),
            knowledge_history=data.get("knowledge_history", [])
        )


class StudentSimulator:
    """
    Simulates student learning behavior and tracks progress.
    """
    
    def __init__(self, student_profiles: Optional[List[StudentProfile]] = None):
        """
        Initialize the student simulator.
        
        Args:
            student_profiles: List of student profiles to simulate
        """
        self.student_profiles = student_profiles or []
        self.simulation_results = {}
    
    def add_student(self, profile: StudentProfile):
        """Add a student profile to the simulator."""
        self.student_profiles.append(profile)
    
    def remove_student(self, student_id: str):
        """Remove a student profile by ID."""
        self.student_profiles = [s for s in self.student_profiles if s.id != student_id]
    
    def generate_diverse_students(
        self, 
        num_students: int = 20,
        include_struggling: bool = True
    ) -> List[StudentProfile]:
        """
        Generate a diverse set of student profiles.
        
        Args:
            num_students: Number of student profiles to generate
            include_struggling: Include struggling students
            
        Returns:
            List of StudentProfile objects
        """
        students = []
        learning_styles = list(LearningStyle)
        
        for i in range(num_students):
            # Assign learning style
            learning_style = random.choice(learning_styles)
            
            # Determine knowledge level
            if include_struggling and i < num_students * 0.2:
                # Struggling students
                knowledge = random.uniform(0.05, 0.25)
                motivation = random.uniform(0.3, 0.6)
                learning_rate = random.uniform(0.1, 0.3)
            elif i < num_students * 0.4:
                # Average students
                knowledge = random.uniform(0.25, 0.55)
                motivation = random.uniform(0.4, 0.7)
                learning_rate = random.uniform(0.25, 0.45)
            else:
                # Above average students
                knowledge = random.uniform(0.55, 0.9)
                motivation = random.uniform(0.6, 1.0)
                learning_rate = random.uniform(0.4, 0.6)
            
            # Create prior knowledge
            prior_knowledge = {
                "fractions": random.uniform(max(0.1, knowledge - 0.2), min(0.9, knowledge + 0.2)),
                "decimals": random.uniform(max(0.1, knowledge - 0.15), min(0.9, knowledge + 0.15)),
                "percentages": random.uniform(max(0.1, knowledge - 0.25), min(0.9, knowledge + 0.1)),
            }
            
            # Create learning preferences
            learning_preferences = {
                "visual": random.uniform(0.3, 1.0),
                "auditory": random.uniform(0.3, 1.0),
                "kinesthetic": random.uniform(0.3, 1.0),
            }
            
            profile = StudentProfile(
                id=f"student_{i+1:03d}",
                learning_style=learning_style,
                knowledge_level=knowledge,
                learning_rate=learning_rate,
                attention_span=random.uniform(5, 30),
                motivation_level=motivation,
                cognitive_load_limit=random.randint(3, 7),
                prior_knowledge=prior_knowledge,
                learning_preferences=learning_preferences
            )
            
            students.append(profile)
        
        self.student_profiles = students
        return students
    
    def simulate_learning(
        self,
        student: StudentProfile,
        teaching_strategy: Dict[str, Any],
        learning_episodes: int = 10
    ) -> Dict[str, Any]:
        """
        Simulate the student's learning journey with a teaching strategy.
        
        Args:
            student: Student profile
            teaching_strategy: Teaching strategy parameters
            learning_episodes: Number of learning episodes to simulate
            
        Returns:
            Dictionary with learning results
        """
        initial_knowledge = student.knowledge_level
        current_knowledge = initial_knowledge
        engagement_history = []
        knowledge_history = [current_knowledge]
        
        for episode in range(learning_episodes):
            # Calculate learning increment
            learning_increment = self._calculate_learning_increment(
                student, teaching_strategy, episode
            )
            
            # Apply learning
            current_knowledge += learning_increment
            current_knowledge = min(current_knowledge, 1.0)
            knowledge_history.append(current_knowledge)
            
            # Track engagement
            engagement = self._calculate_engagement(student, teaching_strategy, episode)
            engagement_history.append(engagement)
        
        final_knowledge = current_knowledge
        knowledge_gain = final_knowledge - initial_knowledge
        
        # Store results
        self.simulation_results[student.id] = {
            "initial_knowledge": initial_knowledge,
            "final_knowledge": final_knowledge,
            "knowledge_gain": knowledge_gain,
            "engagement_history": engagement_history,
            "knowledge_history": knowledge_history,
            "average_engagement": sum(engagement_history) / len(engagement_history) if engagement_history else 0
        }
        
        return self.simulation_results[student.id]
    
    def _calculate_learning_increment(
        self,
        student: StudentProfile,
        strategy: Dict[str, Any],
        episode: int
    ) -> float:
        """Calculate the learning increment for a single episode."""
        
        base_rate = student.learning_rate * 0.05
        
        # Style match effect
        style_match = self._get_style_match(student.learning_style, strategy)
        
        # Strategy effectiveness
        pace_effect = 1 - abs(strategy.get("pace", 1.0) - 1.0) * 0.3
        repetition_effect = min(strategy.get("repetition_count", 3) / 5, 1.0)
        examples_effect = 1.2 if strategy.get("use_examples", True) else 0.8
        analogies_effect = 1 + strategy.get("analogy_intensity", 0.5) * 0.3
        interactive_effect = min(strategy.get("interactive_questions", 5) / 10, 1.0)
        feedback_effect = 1 + strategy.get("feedback_frequency", 0.5) * 0.3
        
        # Motivation and attention
        motivation_effect = student.motivation_level * 0.1
        attention_effect = min(student.attention_span / 20, 1.0) * 0.05
        
        # Calculate base increment
        increment = (
            base_rate *
            style_match *
            pace_effect *
            repetition_effect *
            examples_effect *
            analogies_effect *
            (1 + interactive_effect * 0.2) *
            feedback_effect
        ) + motivation_effect + attention_effect
        
        # Diminishing returns over time (fatigue)
        fatigue_factor = max(1 - (episode * 0.02), 0.5)
        increment *= fatigue_factor
        
        # Cognitive load effect
        cognitive_load = strategy.get("interactive_questions", 5) + strategy.get("repetition_count", 3)
        if cognitive_load > student.cognitive_load_limit:
            overload_penalty = (cognitive_load - student.cognitive_load_limit) * 0.01
            increment *= max(1 - overload_penalty, 0.5)
        
        # Add some randomness
        random_noise = random.uniform(0.8, 1.2)
        increment *= random_noise
        
        return max(increment, 0.0)
    
    def _get_style_match(self, student_style: LearningStyle, strategy: Dict[str, Any]) -> float:
        """Calculate how well strategy matches student's learning style."""
        strategy_focus = strategy.get("learning_style_focus", "mixed")
        student_style_value = student_style.value if isinstance(student_style, LearningStyle) else student_style
        
        if strategy_focus == "mixed" or strategy_focus == student_style_value:
            return 1.2
        return 0.8
    
    def _calculate_engagement(
        self,
        student: StudentProfile,
        strategy: Dict[str, Any],
        episode: int
    ) -> float:
        """Calculate student engagement level for an episode."""
        
        base_engagement = student.motivation_level * 0.7
        
        # Style match effect
        style_match = self._get_style_match(student.learning_style, strategy)
        if style_match > 1.0:
            engagement_boost = 0.1
        else:
            engagement_boost = -0.1
        
        # Pacing effect
        pace = strategy.get("pace", 1.0)
        pacing_effect = 1 - abs(pace - 1.0) * 0.3
        
        # Interactive effect
        interactive = strategy.get("interactive_questions", 5)
        interactive_effect = min(interactive / 8, 1.0) * 0.2
        
        # Fatigue reduces engagement over time
        fatigue = max(1 - episode * 0.015, 0.7)
        
        engagement = (base_engagement + engagement_boost + pacing_effect * 0.1 + interactive_effect) * fatigue
        
        # Add randomness
        engagement += random.uniform(-0.05, 0.05)
        
        return min(max(engagement, 0.0), 1.0)
    
    def get_simulation_results(self, student_id: Optional[str] = None) -> Dict[str, Any]:
        """Get simulation results for a specific student or all students."""
        if student_id:
            return self.simulation_results.get(student_id, {})
        return self.simulation_results
    
    def clear_results(self):
        """Clear all simulation results."""
        self.simulation_results = {}
    
    def save_results(self, filename: str = "simulation_results.json"):
        """Save simulation results to a JSON file."""
        # Convert results to serializable format
        serializable_results = {}
        for student_id, results in self.simulation_results.items():
            serializable_results[student_id] = {
                "initial_knowledge": results["initial_knowledge"],
                "final_knowledge": results["final_knowledge"],
                "knowledge_gain": results["knowledge_gain"],
                "engagement_history": results["engagement_history"],
                "knowledge_history": results["knowledge_history"],
                "average_engagement": results["average_engagement"]
            }
        
        with open(filename, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"Results saved to {filename}")


def main():
    """Test the student simulator."""
    print("Testing Student Simulator...")
    print("-" * 50)
    
    # Create simulator
    simulator = StudentSimulator()
    
    # Generate diverse students
    students = simulator.generate_diverse_students(10, include_struggling=True)
    print(f"Generated {len(students)} student profiles")
    
    # Display a sample student
    sample_student = students[0]
    print(f"\nSample Student:")
    print(f"  ID: {sample_student.id}")
    print(f"  Learning Style: {sample_student.learning_style.value}")
    print(f"  Knowledge Level: {sample_student.knowledge_level:.2f}")
    print(f"  Motivation: {sample_student.motivation_level:.2f}")
    
    # Test a teaching strategy
    test_strategy = {
        "learning_style_focus": "visual",
        "pace": 1.0,
        "repetition_count": 3,
        "use_examples": True,
        "analogy_intensity": 0.5,
        "interactive_questions": 5,
        "feedback_frequency": 0.5
    }
    
    print(f"\nTesting strategy on {len(students)} students...")
    
    # Simulate learning for all students
    results = {}
    for student in students:
        result = simulator.simulate_learning(student, test_strategy, learning_episodes=10)
        results[student.id] = result
    
    # Calculate average results
    avg_knowledge_gain = sum(r["knowledge_gain"] for r in results.values()) / len(results)
    avg_engagement = sum(r["average_engagement"] for r in results.values()) / len(results)
    
    print(f"Average knowledge gain: {avg_knowledge_gain:.4f}")
    print(f"Average engagement: {avg_engagement:.4f}")
    print("\nStudent simulator test complete!")


if __name__ == "__main__":
    main()