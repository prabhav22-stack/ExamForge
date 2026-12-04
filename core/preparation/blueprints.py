"""
core/preparation/blueprints.py
Preparation Blueprint and Essay Architecture Service for ExamForge.
Manages the standard 5-part essay structure (500 words) and 250-word note adaptations.
"""

from typing import Dict, List, Optional

class PreparationBlueprints:
    # 5-Part Standard Essay Structure
    STANDARD_STRUCTURE = [
        "Part 1: Introduction & Contextual Framing (50–75 Words)",
        "Part 2: Core Theoretical Principles & Structural Mechanics (175–200 Words)",
        "Part 3: Thinker Debates & Comparative Perspectives (100 Words)",
        "Part 4: Critical Evaluation & Administrative Shortcomings (75–100 Words)",
        "Part 5: Contemporary Indian Context & Strategic Conclusion (50–75 Words)"
    ]

    # Format Differentiation Rules
    FORMAT_RULES = {
        "20M_ESSAY": {
            "word_limit": 500,
            "page_budget": "4 pages",
            "time_budget_minutes": 32,
            "structure": "5-part academic essay with multiple competing thinkers and Indian administrative examples."
        },
        "10M_SHORT_NOTE": {
            "word_limit": 250,
            "page_budget": "2 pages",
            "time_budget_minutes": 16,
            "structure": "3-part focused response: crisp definition -> 4-6 bulleted core mechanics -> immediate practical illustration."
        }
    }

    @classmethod
    def get_structure_guidelines(cls) -> List[str]:
        return cls.STANDARD_STRUCTURE

    @classmethod
    def get_format_rules(cls, format_type: str) -> Dict[str, any]:
        return cls.FORMAT_RULES.get(format_type, cls.FORMAT_RULES["20M_ESSAY"])
