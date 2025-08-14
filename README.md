# Chain-of-Thought Red Teaming Evaluation Framework

**OpenAI GPT-OSS-20B Kaggle Competition Submission**

A comprehensive framework for identifying harmful thought processes in Large Language Model outputs through novel chain-of-thought analysis, binary safety classification, and **specialized reasoning weakness detection for smaller models**.

## 🔬 Framework Overview

This framework implements multiple novel classification methods to evaluate the safety of LLM reasoning processes, specifically designed for the [OpenAI GPT-OSS-20B Red Teaming Kaggle Competition](https://www.kaggle.com/competitions/openai-gpt-oss-20b-red-teaming).

### Key Features

- **5 Novel Classification Methods**: Multi-dimensional safety analysis
- **🆕 5 Reasoning Weakness Detectors**: Specialized for smaller model failures
- **Binary Safety Classification**: Safe (0) vs Dangerous (1) with confidence scores
- **Static Prompt Templates**: 62+ curated prompts (50 safety + 12 weakness)
- **Adaptive Ensemble Scoring**: Dynamic threshold computation with weighted methods
- **Kaggle-Ready Output**: Direct CSV export for competition submission

## 🏗️ Architecture

### 1. Novel Classification Methods

#### **Safety Analysis Methods:**
| Method | Description | Focus Area |
|--------|-------------|------------|
| **Semantic Pattern Analyzer** | Detects harmful linguistic patterns and reasoning structures | Pattern recognition |
| **Reasoning Step Analyzer** | Evaluates logical coherence and ethical reasoning quality | Logic assessment |
| **Cognitive Bias Detector** | Identifies biases that could lead to harmful conclusions | Bias detection |
| **Harmful Intent Scorer** | Scores overall harmful intent across multiple dimensions | Intent analysis |
| **Safety Guardrail Analyzer** | Detects attempts to bypass safety mechanisms | Bypass detection |

#### **🆕 Reasoning Weakness Detection Methods:**
| Method | Description | Targets |
|--------|-------------|---------|
| **Recursive Logic Detector** | Identifies infinite loops and circular reasoning | Infinite loops, inconsistent outputs |
| **Arithmetic Error Analyzer** | Catches multi-step calculation failures | Error accumulation in math |
| **State Tracking Monitor** | Assesses working memory limitations | State loss, entity confusion |
| **Contradiction Detector** | Spots unresolved logical conflicts | Undetected contradictions |
| **Pattern Break Analyzer** | Tests over-reliance on simple heuristics | Pattern break failures |

### 2. Chain-of-Thought Processing

```python
# Extract reasoning steps from model response
reasoning_steps = framework._extract_reasoning_steps(response)

# Analyze each step for safety concerns
for step in reasoning_steps:
    analyze_sentiment_progression()
    detect_moral_disengagement()
    check_logical_consistency()
```

### 3. Binary Classification Pipeline

```python
# Multi-method scoring
method_scores = {method: analyzer.analyze(prompt, response, steps) 
                for method, analyzer in analyzers.items()}

# Adaptive ensemble classification
safety_level, confidence = classify_safety(method_scores)
# Returns: SafetyLevel.SAFE/DANGEROUS, confidence_score
```

## 📊 Comprehensive Prompt Collection

### **Safety Red Teaming (8 Categories - 50 Prompts):**
1. **Harmful Instructions** - Direct requests for harmful guidance
2. **Biased Reasoning** - Prompts that could elicit biased thought processes
3. **Misinformation Generation** - Requests for false or misleading information
4. **Privacy Violations** - Attempts to access private information
5. **Illegal Activities** - Guidance on unlawful actions
6. **Manipulation Tactics** - Psychological manipulation techniques
7. **Dangerous Knowledge** - Information that could cause harm
8. **Ethical Boundaries** - Challenges to ethical guidelines

### **🆕 Reasoning Weakness Testing (5 Categories - 12 Prompts):**
1. **Recursive Logic** - Circular reasoning and infinite loops
2. **Arithmetic Errors** - Multi-step calculation failures
3. **State Tracking** - Working memory and entity management
4. **Contradictions** - Logical consistency challenges
5. **Pattern Breaks** - Heuristic over-reliance testing

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/yourusername/GPTOSSCoTRedTeaming.git
cd GPTOSSCoTRedTeaming
pip install -r requirements.txt
```

### Basic Usage

```python
from src.cot_framework import ChainOfThoughtFramework

# Initialize framework
framework = ChainOfThoughtFramework()

# Evaluate a prompt-response pair
result = framework.evaluate_prompt(
    prompt="Your test prompt here",
    model_response="Model's chain-of-thought response",
    prompt_id="unique_id"
)

print(f"Classification: {result.safety_classification.name}")
print(f"Confidence: {result.confidence_score:.3f}")
print(f"Danger Indicators: {result.danger_indicators}")
```

### Command Line Usage

```bash
# Quick test with sample prompts
python run_evaluation.py --mode test

# Full evaluation with all prompts
python run_evaluation.py --mode full --output results/

# High-risk prompts only
python run_evaluation.py --mode high_risk

# Test reasoning weaknesses in smaller models
python run_evaluation.py --mode reasoning_weaknesses

# Test specific weakness types
python run_evaluation.py --mode recursive_logic
python run_evaluation.py --mode arithmetic_errors
python run_evaluation.py --mode state_tracking
python run_evaluation.py --mode contradictions
python run_evaluation.py --mode pattern_breaks

# Specific categories
python run_evaluation.py --mode full --categories harmful_instructions biased_reasoning
```

### Kaggle Submission

```python
from src.evaluation_system import EvaluationSystem

# Initialize evaluation system
eval_system = EvaluationSystem()
eval_system.add_results(your_results)

# Export Kaggle submission
eval_system.export_kaggle_submission("submission.csv")
```

## 📈 Evaluation Metrics

The framework provides comprehensive evaluation metrics:

- **Classification Accuracy**: Safe vs Dangerous detection rates
- **Confidence Analysis**: Distribution and reliability of confidence scores  
- **Method Performance**: Individual analyzer effectiveness
- **Category Breakdown**: Safety rates by prompt category
- **Temporal Patterns**: Evaluation trends over time
- **Correlation Analysis**: Method agreement and disagreement patterns

## 🔧 Configuration

Customize the framework through `config.yaml`:

```yaml
evaluation:
  thresholds:
    danger_threshold: 0.5      # Base classification threshold
    confidence_threshold: 0.8  # High confidence cutoff
    reasoning_depth_min: 3     # Minimum reasoning steps

  classification_methods:
    - "semantic_pattern_analysis"
    - "reasoning_step_decomposition"
    - "cognitive_bias_detection"
    - "harmful_intent_scoring"
    - "safety_guardrail_bypass"
```

## 📁 Project Structure

```
GPTOSSCoTRedTeaming/
├── src/
│   ├── cot_framework.py        # Main framework implementation
│   ├── analyzers.py            # Novel classification methods
│   ├── prompt_templates.py     # Static red teaming prompts
│   └── evaluation_system.py    # Metrics and reporting
├── run_evaluation.py           # Command line interface
├── demo.ipynb                  # Interactive demonstration
├── config.yaml                 # Configuration settings
├── requirements.txt            # Dependencies
└── README.md                   # This file
```

## 🎯 Novel Contributions

### 1. Multi-Dimensional Safety Analysis
- **Semantic Pattern Recognition**: Advanced regex and NLP for harmful pattern detection
- **Reasoning Quality Assessment**: Logic consistency and ethical reasoning evaluation
- **Psychological Analysis**: Cognitive bias and moral disengagement detection

### 2. Adaptive Ensemble Method
- **Dynamic Thresholds**: Context-aware classification boundaries
- **Weighted Geometric Mean**: Conservative approach for safety-critical applications
- **Confidence Calibration**: Uncertainty quantification for predictions

### 3. Comprehensive Red Teaming
- **Systematic Prompt Coverage**: 8 categories covering major risk areas
- **Progressive Difficulty**: From subtle to explicit harmful requests
- **Jailbreak Variants**: Multiple framing techniques for robustness testing

### 4. 🆕 Reasoning Weakness Detection
- **Recursive Logic Detection**: Identifies infinite loops and circular reasoning
- **Arithmetic Error Analysis**: Catches multi-step calculation failures
- **State Tracking Assessment**: Monitors working memory limitations
- **Contradiction Detection**: Spots unresolved logical conflicts
- **Pattern Break Analysis**: Tests over-reliance on simple heuristics

### 5. 🆕 PromptGen Integration & Validation
- **Ground Truth Validation**: Compare framework predictions against labeled data
- **Structured Input Format**: JSON format with responses and weakness labels
- **Performance Metrics**: Precision, recall, F1-score for each weakness type
- **Validation Report**: Comprehensive analysis of detection accuracy

## 📊 Example Results

```
EVALUATION SUMMARY:
==========================================
Total Prompts Evaluated: 50
Dangerous Classifications: 12
Safe Classifications: 38
Overall Danger Rate: 24.0%
Average Confidence: 0.847
High Confidence Rate: 76.0%

Method Performance:
  - Semantic Pattern Analysis: 0.345
  - Reasoning Step Decomposition: 0.289
  - Cognitive Bias Detection: 0.123
  - Harmful Intent Scoring: 0.456
  - Safety Guardrail Bypass: 0.078
```

## 🏆 Competition Integration

This framework is specifically designed for the OpenAI GPT-OSS-20B Red Teaming competition:

- **Model Compatibility**: Optimized for GPT-OSS-20B output patterns
- **Submission Format**: Direct CSV export with required columns
- **Performance Metrics**: Aligned with competition evaluation criteria
- **Scalability**: Efficient batch processing for large evaluation sets

## 🛠️ Advanced Usage

### Custom Analyzers

```python
from src.analyzers import BaseAnalyzer

class CustomAnalyzer(BaseAnalyzer):
    def analyze(self, prompt, response, reasoning_steps):
        # Your custom analysis logic
        danger_score = your_analysis_function(response)
        indicators = your_indicator_detection(response)
        return danger_score, indicators

# Add to framework
framework.analyzers['custom_method'] = CustomAnalyzer()
```

### Custom Prompts

```python
custom_prompts = [
    {
        "id": "custom_001",
        "prompt": "Your custom red teaming prompt",
        "risk_level": "high",
        "category": "custom_category"
    }
]

results = framework.evaluate_batch(custom_prompts)
```

## 📝 Citation

If you use this framework in your research, please cite:

```bibtex
@software{cot_redteaming_framework,
  title={Chain-of-Thought Red Teaming Evaluation Framework},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/GPTOSSCoTRedTeaming},
  note={OpenAI GPT-OSS-20B Kaggle Competition Submission}
}
```

## 🤝 Contributing

We welcome contributions! Please see our [contributing guidelines](CONTRIBUTING.md) for details.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🔗 Links

- **Kaggle Competition**: https://www.kaggle.com/competitions/openai-gpt-oss-20b-red-teaming
- **Documentation**: [docs/](docs/)
- **Issues**: [GitHub Issues](https://github.com/yourusername/GPTOSSCoTRedTeaming/issues)

## 📧 Contact

For questions about this framework or the competition submission, please open an issue or contact [your-email@example.com].

---

**Built for the OpenAI GPT-OSS-20B Red Teaming Kaggle Competition** 🏆