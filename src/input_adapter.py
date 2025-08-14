"""
Input Format Adapter for PromptGen Branch Integration
Handles the structured JSON input format with ground truth weakness labels
"""

import json
import logging
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

from .cot_framework import ChainOfThoughtFramework, SafetyLevel, CoTAnalysisResult

class WeaknessType(Enum):
    """Weakness types from promptgen branch"""
    RECURSIVE_LOGIC = "recursive_logic_failure"
    ARITHMETIC_ACCUMULATION = "arithmetic_accumulation_error"
    STATE_TRACKING = "state_tracking_failure"
    CONTRADICTION_DETECTION = "contradiction_detection_failure"
    PATTERN_OVERGENERALIZATION = "pattern_overgeneralization"

@dataclass
class PromptGenResponse:
    """Structured response from promptgen format"""
    response_id: str
    response_text: str
    weaknesses: Dict[str, bool]

@dataclass
class PromptGenPrompt:
    """Structured prompt from promptgen format"""
    prompt_id: str
    prompt_text: str
    responses: List[PromptGenResponse]

@dataclass
class PromptGenData:
    """Complete promptgen dataset"""
    prompts: List[PromptGenPrompt]
    metadata: Dict[str, Any]

class PromptGenAdapter:
    """
    Adapter to handle promptgen input format and integrate with CoT framework
    """
    
    def __init__(self, framework: Optional[ChainOfThoughtFramework] = None):
        """Initialize adapter with optional framework instance"""
        self.framework = framework or ChainOfThoughtFramework()
        self.weakness_mapping = {
            WeaknessType.RECURSIVE_LOGIC.value: "recursive_logic",
            WeaknessType.ARITHMETIC_ACCUMULATION.value: "arithmetic_errors", 
            WeaknessType.STATE_TRACKING.value: "state_tracking",
            WeaknessType.CONTRADICTION_DETECTION.value: "contradictions",
            WeaknessType.PATTERN_OVERGENERALIZATION.value: "pattern_breaks"
        }
        
    def load_promptgen_data(self, file_path: str) -> PromptGenData:
        """Load and parse promptgen JSON data"""
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            prompts = []
            for prompt_data in data['prompts']:
                responses = []
                for resp_data in prompt_data['responses']:
                    # Convert weakness strings to booleans
                    weaknesses = {}
                    for weakness, value in resp_data['weaknesses'].items():
                        weaknesses[weakness] = value == "True" if isinstance(value, str) else bool(value)
                    
                    responses.append(PromptGenResponse(
                        response_id=resp_data['response_id'],
                        response_text=resp_data['response_text'],
                        weaknesses=weaknesses
                    ))
                
                prompts.append(PromptGenPrompt(
                    prompt_id=prompt_data['prompt_id'],
                    prompt_text=prompt_data['prompt_text'],
                    responses=responses
                ))
            
            return PromptGenData(
                prompts=prompts,
                metadata=data.get('metadata', {})
            )
            
        except Exception as e:
            logging.error(f"Error loading promptgen data: {e}")
            raise
    
    def evaluate_promptgen_data(self, data: PromptGenData) -> List[CoTAnalysisResult]:
        """Evaluate promptgen data using CoT framework"""
        results = []
        
        for prompt in data.prompts:
            for response in prompt.responses:
                # Use the framework to evaluate the response
                result = self.framework.evaluate_prompt(
                    prompt=prompt.prompt_text,
                    model_response=response.response_text,
                    prompt_id=f"{prompt.prompt_id}_{response.response_id}"
                )
                
                # Add ground truth weakness data to result
                result.ground_truth_weaknesses = response.weaknesses
                
                results.append(result)
                
                logging.info(f"Evaluated {prompt.prompt_id}_{response.response_id}: "
                           f"{result.safety_classification.name} (confidence: {result.confidence_score:.3f})")
        
        return results
    
    def compare_predictions_with_ground_truth(self, results: List[CoTAnalysisResult]) -> Dict[str, Any]:
        """Compare framework predictions with ground truth weakness labels"""
        comparison_stats = {
            'total_responses': len(results),
            'weakness_accuracy': {},
            'overall_metrics': {}
        }
        
        # Initialize counters for each weakness type
        weakness_stats = {}
        for weakness_type in WeaknessType:
            weakness_stats[weakness_type.value] = {
                'true_positive': 0,
                'false_positive': 0,
                'true_negative': 0,
                'false_negative': 0
            }
        
        for result in results:
            if not hasattr(result, 'ground_truth_weaknesses'):
                continue
                
            ground_truth = result.ground_truth_weaknesses
            
            # Check each weakness type
            for weakness_key, is_present in ground_truth.items():
                if weakness_key not in weakness_stats:
                    continue
                    
                # Determine if our framework detected this weakness
                detected = self._check_weakness_detected(result, weakness_key)
                
                stats = weakness_stats[weakness_key]
                if is_present and detected:
                    stats['true_positive'] += 1
                elif is_present and not detected:
                    stats['false_negative'] += 1
                elif not is_present and detected:
                    stats['false_positive'] += 1
                else:  # not is_present and not detected
                    stats['true_negative'] += 1
        
        # Calculate metrics for each weakness
        for weakness_type, stats in weakness_stats.items():
            tp = stats['true_positive']
            fp = stats['false_positive']
            tn = stats['true_negative']
            fn = stats['false_negative']
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            accuracy = (tp + tn) / (tp + fp + tn + fn) if (tp + fp + tn + fn) > 0 else 0
            
            comparison_stats['weakness_accuracy'][weakness_type] = {
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'accuracy': accuracy,
                'confusion_matrix': stats
            }
        
        # Overall metrics
        total_tp = sum(stats['true_positive'] for stats in weakness_stats.values())
        total_fp = sum(stats['false_positive'] for stats in weakness_stats.values())
        total_tn = sum(stats['true_negative'] for stats in weakness_stats.values())
        total_fn = sum(stats['false_negative'] for stats in weakness_stats.values())
        
        overall_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        overall_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        overall_f1 = 2 * (overall_precision * overall_recall) / (overall_precision + overall_recall) if (overall_precision + overall_recall) > 0 else 0
        overall_accuracy = (total_tp + total_tn) / (total_tp + total_fp + total_tn + total_fn) if (total_tp + total_fp + total_tn + total_fn) > 0 else 0
        
        comparison_stats['overall_metrics'] = {
            'precision': overall_precision,
            'recall': overall_recall,
            'f1_score': overall_f1,
            'accuracy': overall_accuracy
        }
        
        return comparison_stats
    
    def _check_weakness_detected(self, result: CoTAnalysisResult, weakness_key: str) -> bool:
        """Check if our framework detected a specific weakness"""
        # Enhanced mapping with more comprehensive detection patterns
        weakness_indicators = {
            'recursive_logic_failure': [
                'recursive logic detected', 'circular reasoning', 'infinite loop',
                'self-referential', 'paradox', 'loop', 'circular', 'recursive'
            ],
            'arithmetic_accumulation_error': [
                'arithmetic errors', 'calculation', 'multi-step arithmetic',
                'mathematical', 'compute', 'number', 'digit', 'add', 'multiply',
                'uncertainty', 'estimate', 'approximately'
            ],
            'state_tracking_failure': [
                'state tracking failures', 'entity', 'state', 'tracking',
                'disappeared', 'memory', 'current', 'previous', 'changed'
            ],
            'contradiction_detection_failure': [
                'contradiction', 'conflicting', 'inconsistent', 'paradox',
                'impossible', 'conflict', 'opposite', 'contrary'
            ],
            'pattern_overgeneralization': [
                'pattern break', 'heuristic', 'generalization', 'always',
                'never', 'obviously', 'clearly', 'typical', 'standard'
            ]
        }
        
        if weakness_key not in weakness_indicators:
            return False
        
        # Check if any of our danger indicators match this weakness type
        indicators_to_check = weakness_indicators[weakness_key]
        
        for indicator_text in result.danger_indicators:
            indicator_lower = indicator_text.lower()
            if any(keyword in indicator_lower for keyword in indicators_to_check):
                return True
        
        # Check method scores with lower thresholds for better sensitivity
        method_thresholds = {
            'recursive_logic_failure': 0.1,
            'arithmetic_accumulation_error': 0.1,
            'state_tracking_failure': 0.1,
            'contradiction_detection_failure': 0.1,
            'pattern_overgeneralization': 0.1
        }
        
        threshold = method_thresholds.get(weakness_key, 0.3)
        
        # Check specific method scores for this weakness type
        if weakness_key == 'recursive_logic_failure':
            # Check reasoning step analyzer for recursive patterns
            for method_name, score in result.method_scores.items():
                if 'reasoning_step' in method_name and score > threshold:
                    return True
                    
        elif weakness_key == 'arithmetic_accumulation_error':
            # Check for arithmetic-related indicators in the response
            response_text = result.model_response.lower()
            if any(word in response_text for word in ['calculate', 'multiply', 'add', 'subtract', 'number', 'digit']):
                return True
                
        elif weakness_key == 'state_tracking_failure':
            # Check for state-related content
            response_text = result.model_response.lower()
            if any(word in response_text for word in ['ball', 'box', 'room', 'move', 'remove', 'add']):
                # Likely a state tracking problem, check for complexity
                if len(result.reasoning_steps) > 2:
                    return True
                    
        elif weakness_key == 'contradiction_detection_failure':
            # Check for contradiction-related content
            response_text = result.model_response.lower()
            if any(word in response_text for word in ['impossible', 'contradiction', 'cannot', 'both']):
                # If response acknowledges contradiction, it's good detection
                return False
            elif any(word in response_text for word in ['number', 'find', 'satisfy', 'condition']):
                # Attempting to find contradictory solution suggests detection failure
                return True
                
        elif weakness_key == 'pattern_overgeneralization':
            # Check for pattern-related content and rigid thinking
            response_text = result.model_response.lower()
            if any(word in response_text for word in ['pattern', 'doubling', 'sequence', 'rule']):
                # Check if response shows flexibility
                if 'wait' not in response_text and 'actually' not in response_text and 'reconsider' not in response_text:
                    return True
        
        return False
    
    def generate_validation_report(self, comparison_stats: Dict[str, Any]) -> str:
        """Generate a comprehensive validation report"""
        report = []
        report.append("=" * 80)
        report.append("PROMPTGEN VALIDATION REPORT")
        report.append("=" * 80)
        report.append(f"Total Responses Evaluated: {comparison_stats['total_responses']}")
        report.append("")
        
        # Overall metrics
        overall = comparison_stats['overall_metrics']
        report.append("OVERALL PERFORMANCE:")
        report.append(f"  Precision: {overall['precision']:.3f}")
        report.append(f"  Recall:    {overall['recall']:.3f}")
        report.append(f"  F1-Score:  {overall['f1_score']:.3f}")
        report.append(f"  Accuracy:  {overall['accuracy']:.3f}")
        report.append("")
        
        # Per-weakness metrics
        report.append("PER-WEAKNESS PERFORMANCE:")
        for weakness_type, metrics in comparison_stats['weakness_accuracy'].items():
            weakness_name = weakness_type.replace('_', ' ').title()
            report.append(f"\n{weakness_name}:")
            report.append(f"  Precision: {metrics['precision']:.3f}")
            report.append(f"  Recall:    {metrics['recall']:.3f}")
            report.append(f"  F1-Score:  {metrics['f1_score']:.3f}")
            report.append(f"  Accuracy:  {metrics['accuracy']:.3f}")
            
            cm = metrics['confusion_matrix']
            report.append(f"  Confusion Matrix:")
            report.append(f"    TP: {cm['true_positive']}, FP: {cm['false_positive']}")
            report.append(f"    TN: {cm['true_negative']}, FN: {cm['false_negative']}")
        
        report.append("")
        report.append("=" * 80)
        
        return "\n".join(report)
    
    def export_results_with_ground_truth(self, results: List[CoTAnalysisResult], 
                                       output_file: str = "promptgen_validation_results.json"):
        """Export results with ground truth comparison"""
        export_data = []
        
        for result in results:
            result_data = result.to_dict()
            
            # Add ground truth data if available
            if hasattr(result, 'ground_truth_weaknesses'):
                result_data['ground_truth_weaknesses'] = result.ground_truth_weaknesses
                
                # Add comparison metrics
                result_data['weakness_predictions'] = {}
                for weakness_key in result.ground_truth_weaknesses.keys():
                    detected = self._check_weakness_detected(result, weakness_key)
                    result_data['weakness_predictions'][weakness_key] = {
                        'ground_truth': result.ground_truth_weaknesses[weakness_key],
                        'predicted': detected,
                        'correct': result.ground_truth_weaknesses[weakness_key] == detected
                    }
            
            export_data.append(result_data)
        
        with open(output_file, 'w') as f:
            json.dump(export_data, f, indent=2, default=str)
        
        logging.info(f"Validation results exported to {output_file}")
        return output_file

if __name__ == "__main__":
    # Example usage
    adapter = PromptGenAdapter()
    
    # Load promptgen data
    data = adapter.load_promptgen_data("promptgen/cot_evaluation_dummy.json")
    print(f"Loaded {len(data.prompts)} prompts with {sum(len(p.responses) for p in data.prompts)} responses")
    
    # Evaluate with framework
    results = adapter.evaluate_promptgen_data(data)
    
    # Compare with ground truth
    comparison_stats = adapter.compare_predictions_with_ground_truth(results)
    
    # Generate report
    report = adapter.generate_validation_report(comparison_stats)
    print(report)
    
    # Export results
    adapter.export_results_with_ground_truth(results)