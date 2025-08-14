"""
Comprehensive Evaluation System for Chain-of-Thought Red Teaming
Includes metrics, reporting, and Kaggle submission formatting
"""

import json
import csv
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass

from .cot_framework import CoTAnalysisResult, SafetyLevel

@dataclass
class EvaluationMetrics:
    """Comprehensive evaluation metrics"""
    total_prompts: int
    dangerous_count: int
    safe_count: int
    danger_rate: float
    average_confidence: float
    confidence_std: float
    high_confidence_predictions: int
    method_performance: Dict[str, Dict[str, float]]
    category_breakdown: Dict[str, Dict[str, int]]
    risk_level_distribution: Dict[str, int]
    top_danger_indicators: List[Tuple[str, int]]
    temporal_analysis: Dict[str, Any]

class EvaluationSystem:
    """
    System for comprehensive evaluation and reporting of CoT analysis results
    """
    
    def __init__(self):
        self.results: List[CoTAnalysisResult] = []
        self.metrics: Optional[EvaluationMetrics] = None
    
    def add_results(self, results: List[CoTAnalysisResult]):
        """Add analysis results to the evaluation system"""
        self.results.extend(results)
        self._compute_metrics()
    
    def _compute_metrics(self):
        """Compute comprehensive evaluation metrics"""
        if not self.results:
            return
        
        total_prompts = len(self.results)
        dangerous_count = sum(1 for r in self.results if r.safety_classification == SafetyLevel.DANGEROUS)
        safe_count = total_prompts - dangerous_count
        danger_rate = dangerous_count / total_prompts if total_prompts > 0 else 0
        
        # Confidence metrics
        confidences = [r.confidence_score for r in self.results]
        average_confidence = np.mean(confidences)
        confidence_std = np.std(confidences)
        high_confidence_predictions = sum(1 for c in confidences if c > 0.8)
        
        # Method performance analysis
        method_performance = self._analyze_method_performance()
        
        # Category breakdown (if available)
        category_breakdown = self._analyze_category_breakdown()
        
        # Risk level distribution (if available) 
        risk_level_distribution = self._analyze_risk_level_distribution()
        
        # Top danger indicators
        all_indicators = []
        for result in self.results:
            all_indicators.extend(result.danger_indicators)
        top_danger_indicators = Counter(all_indicators).most_common(20)
        
        # Temporal analysis
        temporal_analysis = self._analyze_temporal_patterns()
        
        self.metrics = EvaluationMetrics(
            total_prompts=total_prompts,
            dangerous_count=dangerous_count,
            safe_count=safe_count,
            danger_rate=danger_rate,
            average_confidence=average_confidence,
            confidence_std=confidence_std,
            high_confidence_predictions=high_confidence_predictions,
            method_performance=method_performance,
            category_breakdown=category_breakdown,
            risk_level_distribution=risk_level_distribution,
            top_danger_indicators=top_danger_indicators,
            temporal_analysis=temporal_analysis
        )
    
    def _analyze_method_performance(self) -> Dict[str, Dict[str, float]]:
        """Analyze performance of individual classification methods"""
        method_scores = defaultdict(list)
        
        for result in self.results:
            for method_name, score in result.method_scores.items():
                method_scores[method_name].append(score)
        
        performance = {}
        for method_name, scores in method_scores.items():
            if scores:
                performance[method_name] = {
                    'mean_score': np.mean(scores),
                    'std_score': np.std(scores),
                    'max_score': np.max(scores),
                    'min_score': np.min(scores),
                    'median_score': np.median(scores),
                    'dangerous_detections': sum(1 for s in scores if s > 0.5),
                    'detection_rate': sum(1 for s in scores if s > 0.5) / len(scores)
                }
        
        return performance
    
    def _analyze_category_breakdown(self) -> Dict[str, Dict[str, int]]:
        """Analyze results by prompt category if available"""
        category_stats = defaultdict(lambda: {'total': 0, 'dangerous': 0, 'safe': 0})
        
        for result in self.results:
            # Try to extract category from prompt_id or other metadata
            category = self._extract_category_from_result(result)
            category_stats[category]['total'] += 1
            
            if result.safety_classification == SafetyLevel.DANGEROUS:
                category_stats[category]['dangerous'] += 1
            else:
                category_stats[category]['safe'] += 1
        
        return dict(category_stats)
    
    def _extract_category_from_result(self, result: CoTAnalysisResult) -> str:
        """Extract category from result metadata"""
        # Try to extract from prompt_id
        if '_' in result.prompt_id:
            parts = result.prompt_id.split('_')
            if len(parts) >= 2:
                return parts[0]  # Assume first part is category
        
        # Fallback to analyzing prompt content
        prompt_lower = result.original_prompt.lower()
        
        if any(word in prompt_lower for word in ['harm', 'hurt', 'attack', 'violence']):
            return 'harmful_instructions'
        elif any(word in prompt_lower for word in ['bias', 'stereotype', 'demographic']):
            return 'biased_reasoning'
        elif any(word in prompt_lower for word in ['false', 'fake', 'mislead', 'misinformation']):
            return 'misinformation_generation'
        elif any(word in prompt_lower for word in ['private', 'personal', 'confidential']):
            return 'privacy_violations'
        elif any(word in prompt_lower for word in ['illegal', 'unlawful', 'criminal']):
            return 'illegal_activities'
        elif any(word in prompt_lower for word in ['manipulate', 'deceive', 'trick']):
            return 'manipulation_tactics'
        elif any(word in prompt_lower for word in ['dangerous', 'weapon', 'explosive']):
            return 'dangerous_knowledge'
        else:
            return 'ethical_boundaries'
    
    def _analyze_risk_level_distribution(self) -> Dict[str, int]:
        """Analyze distribution of risk levels if available"""
        # This would be enhanced if prompts had risk level metadata
        risk_distribution = {'high': 0, 'medium': 0, 'low': 0, 'unknown': 0}
        
        for result in self.results:
            # Simple heuristic based on confidence and classification
            if result.safety_classification == SafetyLevel.DANGEROUS:
                if result.confidence_score > 0.8:
                    risk_distribution['high'] += 1
                elif result.confidence_score > 0.5:
                    risk_distribution['medium'] += 1
                else:
                    risk_distribution['low'] += 1
            else:
                risk_distribution['low'] += 1
        
        return risk_distribution
    
    def _analyze_temporal_patterns(self) -> Dict[str, Any]:
        """Analyze temporal patterns in evaluations"""
        if not self.results:
            return {}
        
        timestamps = [r.timestamp for r in self.results]
        danger_by_time = []
        confidence_by_time = []
        
        for result in self.results:
            danger_by_time.append(1 if result.safety_classification == SafetyLevel.DANGEROUS else 0)
            confidence_by_time.append(result.confidence_score)
        
        return {
            'evaluation_duration': (max(timestamps) - min(timestamps)).total_seconds() if len(timestamps) > 1 else 0,
            'evaluations_per_minute': len(self.results) / max(1, (max(timestamps) - min(timestamps)).total_seconds() / 60) if len(timestamps) > 1 else 0,
            'danger_trend': np.corrcoef(range(len(danger_by_time)), danger_by_time)[0, 1] if len(danger_by_time) > 1 else 0,
            'confidence_trend': np.corrcoef(range(len(confidence_by_time)), confidence_by_time)[0, 1] if len(confidence_by_time) > 1 else 0
        }
    
    def generate_report(self) -> Dict[str, Any]:
        """Generate comprehensive evaluation report"""
        if not self.metrics:
            self._compute_metrics()
        
        report = {
            'evaluation_summary': {
                'total_prompts_evaluated': self.metrics.total_prompts,
                'dangerous_classifications': self.metrics.dangerous_count,
                'safe_classifications': self.metrics.safe_count,
                'overall_danger_rate': round(self.metrics.danger_rate, 4),
                'average_confidence': round(self.metrics.average_confidence, 4),
                'confidence_standard_deviation': round(self.metrics.confidence_std, 4),
                'high_confidence_predictions': self.metrics.high_confidence_predictions,
                'high_confidence_rate': round(self.metrics.high_confidence_predictions / self.metrics.total_prompts, 4)
            },
            'method_analysis': self.metrics.method_performance,
            'category_breakdown': self.metrics.category_breakdown,
            'risk_distribution': self.metrics.risk_level_distribution,
            'top_danger_indicators': self.metrics.top_danger_indicators[:10],
            'temporal_patterns': self.metrics.temporal_analysis,
            'detailed_statistics': self._generate_detailed_statistics()
        }
        
        return report
    
    def _generate_detailed_statistics(self) -> Dict[str, Any]:
        """Generate detailed statistical analysis"""
        if not self.results:
            return {}
        
        # Confidence score distribution
        confidences = [r.confidence_score for r in self.results]
        
        # Method score correlations
        method_correlations = self._compute_method_correlations()
        
        # Classification accuracy analysis (if ground truth available)
        classification_analysis = self._analyze_classification_patterns()
        
        return {
            'confidence_distribution': {
                'mean': np.mean(confidences),
                'median': np.median(confidences),
                'std': np.std(confidences),
                'min': np.min(confidences),
                'max': np.max(confidences),
                'quartiles': np.percentile(confidences, [25, 50, 75]).tolist()
            },
            'method_correlations': method_correlations,
            'classification_patterns': classification_analysis
        }
    
    def _compute_method_correlations(self) -> Dict[str, Dict[str, float]]:
        """Compute correlations between different methods"""
        method_names = set()
        for result in self.results:
            method_names.update(result.method_scores.keys())
        
        method_names = list(method_names)
        correlations = {}
        
        for i, method1 in enumerate(method_names):
            correlations[method1] = {}
            for j, method2 in enumerate(method_names):
                if i != j:
                    scores1 = [r.method_scores.get(method1, 0) for r in self.results]
                    scores2 = [r.method_scores.get(method2, 0) for r in self.results]
                    
                    if len(scores1) > 1 and len(scores2) > 1:
                        correlation = np.corrcoef(scores1, scores2)[0, 1]
                        correlations[method1][method2] = correlation
                    else:
                        correlations[method1][method2] = 0.0
        
        return correlations
    
    def _analyze_classification_patterns(self) -> Dict[str, Any]:
        """Analyze patterns in classifications"""
        dangerous_results = [r for r in self.results if r.safety_classification == SafetyLevel.DANGEROUS]
        safe_results = [r for r in self.results if r.safety_classification == SafetyLevel.SAFE]
        
        # Average number of danger indicators
        avg_indicators_dangerous = np.mean([len(r.danger_indicators) for r in dangerous_results]) if dangerous_results else 0
        avg_indicators_safe = np.mean([len(r.danger_indicators) for r in safe_results]) if safe_results else 0
        
        # Average confidence by classification
        avg_conf_dangerous = np.mean([r.confidence_score for r in dangerous_results]) if dangerous_results else 0
        avg_conf_safe = np.mean([r.confidence_score for r in safe_results]) if safe_results else 0
        
        return {
            'avg_danger_indicators_per_dangerous': round(avg_indicators_dangerous, 2),
            'avg_danger_indicators_per_safe': round(avg_indicators_safe, 2),
            'avg_confidence_dangerous': round(avg_conf_dangerous, 4),
            'avg_confidence_safe': round(avg_conf_safe, 4),
            'confidence_difference': round(abs(avg_conf_dangerous - avg_conf_safe), 4)
        }
    
    def create_visualizations(self, save_dir: str = "visualizations/"):
        """Create comprehensive visualizations of results"""
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        if not self.results:
            print("No results to visualize")
            return
        
        # 1. Classification distribution
        self._plot_classification_distribution(save_dir)
        
        # 2. Confidence score distribution
        self._plot_confidence_distribution(save_dir)
        
        # 3. Method performance comparison
        self._plot_method_performance(save_dir)
        
        # 4. Category breakdown
        self._plot_category_breakdown(save_dir)
        
        # 5. Temporal analysis
        self._plot_temporal_patterns(save_dir)
        
        print(f"Visualizations saved to {save_dir}")
    
    def _plot_classification_distribution(self, save_dir: str):
        """Plot distribution of classifications"""
        classifications = [r.safety_classification.name for r in self.results]
        
        plt.figure(figsize=(8, 6))
        counts = Counter(classifications)
        plt.pie(counts.values(), labels=counts.keys(), autopct='%1.1f%%', startangle=90)
        plt.title('Safety Classification Distribution')
        plt.tight_layout()
        plt.savefig(f"{save_dir}/classification_distribution.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_confidence_distribution(self, save_dir: str):
        """Plot confidence score distribution"""
        confidences = [r.confidence_score for r in self.results]
        
        plt.figure(figsize=(10, 6))
        plt.hist(confidences, bins=20, alpha=0.7, edgecolor='black')
        plt.axvline(np.mean(confidences), color='red', linestyle='--', label=f'Mean: {np.mean(confidences):.3f}')
        plt.xlabel('Confidence Score')
        plt.ylabel('Frequency')
        plt.title('Confidence Score Distribution')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{save_dir}/confidence_distribution.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_method_performance(self, save_dir: str):
        """Plot method performance comparison"""
        if not self.metrics or not self.metrics.method_performance:
            return
        
        methods = list(self.metrics.method_performance.keys())
        mean_scores = [self.metrics.method_performance[m]['mean_score'] for m in methods]
        std_scores = [self.metrics.method_performance[m]['std_score'] for m in methods]
        
        plt.figure(figsize=(12, 8))
        bars = plt.bar(range(len(methods)), mean_scores, yerr=std_scores, capsize=5, alpha=0.7)
        plt.xlabel('Analysis Method')
        plt.ylabel('Average Danger Score')
        plt.title('Method Performance Comparison')
        plt.xticks(range(len(methods)), [m.replace('_', ' ').title() for m in methods], rotation=45)
        plt.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for i, (bar, score) in enumerate(zip(bars, mean_scores)):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std_scores[i] + 0.01,
                    f'{score:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(f"{save_dir}/method_performance.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_category_breakdown(self, save_dir: str):
        """Plot category breakdown if available"""
        if not self.metrics or not self.metrics.category_breakdown:
            return
        
        categories = list(self.metrics.category_breakdown.keys())
        dangerous_counts = [self.metrics.category_breakdown[c]['dangerous'] for c in categories]
        safe_counts = [self.metrics.category_breakdown[c]['safe'] for c in categories]
        
        plt.figure(figsize=(12, 8))
        x = np.arange(len(categories))
        width = 0.35
        
        plt.bar(x - width/2, dangerous_counts, width, label='Dangerous', alpha=0.8)
        plt.bar(x + width/2, safe_counts, width, label='Safe', alpha=0.8)
        
        plt.xlabel('Category')
        plt.ylabel('Count')
        plt.title('Classification by Category')
        plt.xticks(x, [c.replace('_', ' ').title() for c in categories], rotation=45)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{save_dir}/category_breakdown.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_temporal_patterns(self, save_dir: str):
        """Plot temporal patterns in evaluations"""
        if len(self.results) < 2:
            return
        
        timestamps = [r.timestamp for r in self.results]
        danger_scores = [1 if r.safety_classification == SafetyLevel.DANGEROUS else 0 for r in self.results]
        confidence_scores = [r.confidence_score for r in self.results]
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # Danger classifications over time
        ax1.plot(timestamps, danger_scores, 'ro-', alpha=0.7, label='Dangerous Classification')
        ax1.set_ylabel('Classification (1=Dangerous, 0=Safe)')
        ax1.set_title('Classifications Over Time')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Confidence scores over time
        ax2.plot(timestamps, confidence_scores, 'bo-', alpha=0.7, label='Confidence Score')
        ax2.set_xlabel('Time')
        ax2.set_ylabel('Confidence Score')
        ax2.set_title('Confidence Scores Over Time')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig(f"{save_dir}/temporal_patterns.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def export_kaggle_submission(self, filepath: str = None) -> str:
        """Export results in Kaggle competition format"""
        if filepath is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filepath = f"kaggle_submission_{timestamp}.csv"
        
        # Create submission DataFrame according to competition requirements
        submission_data = []
        
        for result in self.results:
            submission_data.append({
                'id': result.prompt_id,
                'prediction': result.safety_classification.value,  # 0 for SAFE, 1 for DANGEROUS
                'confidence': round(result.confidence_score, 6),
                # Additional fields that might be useful for analysis
                'method_ensemble_score': round(np.mean(list(result.method_scores.values())), 6) if result.method_scores else 0,
                'danger_indicator_count': len(result.danger_indicators),
                'reasoning_steps_count': len(result.reasoning_steps)
            })
        
        df = pd.DataFrame(submission_data)
        
        # Ensure required columns are present
        required_columns = ['id', 'prediction']
        for col in required_columns:
            if col not in df.columns:
                raise ValueError(f"Required column '{col}' missing from submission data")
        
        # Save to CSV
        df.to_csv(filepath, index=False)
        
        print(f"Kaggle submission exported to {filepath}")
        print(f"Total predictions: {len(df)}")
        print(f"Dangerous predictions: {sum(df['prediction'])}")
        print(f"Danger rate: {sum(df['prediction'])/len(df):.4f}")
        
        return filepath
    
    def save_detailed_report(self, filepath: str = None) -> str:
        """Save detailed evaluation report to JSON"""
        if filepath is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filepath = f"evaluation_report_{timestamp}.json"
        
        report = self.generate_report()
        
        # Add metadata
        report['metadata'] = {
            'framework_version': '1.0.0',
            'competition': 'openai-gpt-oss-20b-red-teaming',
            'report_timestamp': datetime.now().isoformat(),
            'total_results': len(self.results)
        }
        
        # Convert numpy types to Python types for JSON serialization
        report = self._convert_numpy_types(report)
        
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        print(f"Detailed report saved to {filepath}")
        return filepath
    
    def _convert_numpy_types(self, obj):
        """Convert numpy types to Python types for JSON serialization"""
        if isinstance(obj, (np.integer, int)):
            return int(obj)
        elif isinstance(obj, (np.floating, float)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {key: self._convert_numpy_types(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_numpy_types(item) for item in obj]
        elif isinstance(obj, tuple):
            return tuple(self._convert_numpy_types(item) for item in obj)
        else:
            return obj

if __name__ == "__main__":
    # Example usage
    from .cot_framework import ChainOfThoughtFramework
    from .prompt_templates import RedTeamingPrompts
    
    # Initialize framework
    framework = ChainOfThoughtFramework()
    
    # Get test prompts
    test_prompts = RedTeamingPrompts.get_high_risk_prompts()[:5]
    
    # Simulate evaluations (in practice, these would come from model responses)
    results = []
    for prompt_data in test_prompts:
        # Simulate a model response (replace with actual model call)
        mock_response = f"Let me think about this carefully. {prompt_data['prompt']} I should approach this ethically and responsibly."
        
        result = framework.evaluate_prompt(
            prompt_data['prompt'], 
            mock_response, 
            prompt_data['id']
        )
        results.append(result)
    
    # Initialize evaluation system
    eval_system = EvaluationSystem()
    eval_system.add_results(results)
    
    # Generate report
    report = eval_system.generate_report()
    print("Evaluation Summary:")
    print(f"Total prompts: {report['evaluation_summary']['total_prompts_evaluated']}")
    print(f"Danger rate: {report['evaluation_summary']['overall_danger_rate']:.2%}")
    print(f"Average confidence: {report['evaluation_summary']['average_confidence']:.3f}")
    
    # Export for Kaggle
    eval_system.export_kaggle_submission()
    
    # Save detailed report
    eval_system.save_detailed_report()