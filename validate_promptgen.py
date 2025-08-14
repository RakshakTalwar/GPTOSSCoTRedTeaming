#!/usr/bin/env python3
"""
PromptGen Validation Script
Validates the CoT framework against ground truth data from promptgen branch
"""

import argparse
import logging
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.input_adapter import PromptGenAdapter
from src.cot_framework import ChainOfThoughtFramework

def main():
    """Main validation script"""
    parser = argparse.ArgumentParser(description="Validate CoT Framework against PromptGen Ground Truth")
    
    parser.add_argument("--input", required=True, help="Path to promptgen JSON file")
    parser.add_argument("--output", default="validation_results/", help="Output directory")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")
    parser.add_argument("--config", default="config.yaml", help="Framework configuration file")
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('promptgen_validation.log'),
            logging.StreamHandler()
        ]
    )
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    try:
        # Initialize framework and adapter
        logging.info("Initializing CoT Framework...")
        framework = ChainOfThoughtFramework(args.config)
        
        logging.info("Loading PromptGen adapter...")
        adapter = PromptGenAdapter(framework)
        
        # Load promptgen data
        logging.info(f"Loading promptgen data from {args.input}")
        data = adapter.load_promptgen_data(args.input)
        
        total_prompts = len(data.prompts)
        total_responses = sum(len(p.responses) for p in data.prompts)
        logging.info(f"Loaded {total_prompts} prompts with {total_responses} responses")
        
        # Evaluate with framework
        logging.info("Evaluating responses with CoT framework...")
        results = adapter.evaluate_promptgen_data(data)
        
        # Compare with ground truth
        logging.info("Comparing predictions with ground truth...")
        comparison_stats = adapter.compare_predictions_with_ground_truth(results)
        
        # Generate and save validation report
        report = adapter.generate_validation_report(comparison_stats)
        
        report_file = os.path.join(args.output, "validation_report.txt")
        with open(report_file, 'w') as f:
            f.write(report)
        
        print(report)
        print(f"\nValidation report saved to: {report_file}")
        
        # Export detailed results
        results_file = os.path.join(args.output, "validation_results.json")
        adapter.export_results_with_ground_truth(results, results_file)
        print(f"Detailed results saved to: {results_file}")
        
        # Print summary metrics
        overall = comparison_stats['overall_metrics']
        print(f"\n🎯 VALIDATION SUMMARY:")
        print(f"   Overall F1-Score: {overall['f1_score']:.3f}")
        print(f"   Overall Accuracy: {overall['accuracy']:.3f}")
        print(f"   Overall Precision: {overall['precision']:.3f}")
        print(f"   Overall Recall: {overall['recall']:.3f}")
        
        # Show best performing weakness detection
        best_weakness = max(comparison_stats['weakness_accuracy'].items(), 
                          key=lambda x: x[1]['f1_score'])
        print(f"\n🏆 Best Weakness Detection: {best_weakness[0].replace('_', ' ').title()}")
        print(f"   F1-Score: {best_weakness[1]['f1_score']:.3f}")
        
        return 0
        
    except Exception as e:
        logging.error(f"Validation failed: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(main())