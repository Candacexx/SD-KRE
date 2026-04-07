# SD-KRE: A Method for Structural Decoupling and Knowledge Reuse Evolution of Reinforcement Learning Reward Functions Assisted by Large Language Models

An improved version based on the modular concept of Eureka, implementing modular attribution analysis and knowledge accumulation for reward functions.

## Core Features

### 1. Modular Reward Function Analysis
- **Automatic Component Extraction**: Automatically identifies reward components from LLM-generated reward functions
- **Importance Quantification**: Analyzes component importance based on Tensorboard logs
- **Component Database**: Stores and manages historical high-value components

### 2. Knowledge Accumulation and Reuse
- **Historical Component Reference**: Provides historical high-value components as references in subsequent iterations
- **Progressive Improvement**: Guides LLM to reuse effective components and improve suboptimal ones
- **Cross-Task Knowledge Sharing**: Component database can be shared across similar tasks

### 3. Enhanced Prompt System
- **Modular Design Guidance**: Guides LLM to design modular and interpretable reward functions
- **Historical Context**: Dynamically injects historical component information
- **Quality Requirements**: Clearly defines component design specifications

## File Structure

```
sd-kre/
├── utils/
│   ├── component_analyzer.py      # Component analyzer
│   ├── counterfactual_analyzer.py # Counterfactual analyzer (experimental)
│   └── prompts/
│       └── initial_system_enhanced.txt  # Enhanced system prompts
├── sd_kre.py                    # Main program
├── cfg/
│   └── config_modular.yaml       # Modular configuration example
└── README.md      # This document
```

## Installation

SD-KRE requires Python ≥ 3.8. We have tested on Ubuntu 20.04 and 22.04.

1. Create a new conda environment:
    ```
    conda create -n sd-kre python=3.8
    conda activate sd-kre
    ```

2. Install IsaacGym (tested with `Preview Release 4/4`). Follow the [instructions](https://developer.nvidia.com/isaac-gym) to download the package.
```	
tar -xvf IsaacGym_Preview_4_Package.tar.gz
cd isaacgym/python
pip install -e .
(Test installation) python examples/joint_monkey.py
```

3. Install SD-KRE
```
git clone https://github.com/Candacexx/SD-KRE.git
cd SD-KRE; pip install -e .
cd isaacgymenvs; pip install -e .
cd ../rl_games; pip install -e .
```

4. SD-KRE currently uses Qwen API for language model queries. You need to have a Qwen API key. Then, set the environment variable in the terminal:
```
export DASHSCOPE_API_KEY="YOUR_API_KEY"
```

## Usage

### Basic Usage

```bash
cd sd-kre
python sd_kre.py env=cartpole sample=4 iteration=3
```

### Using Modular Configuration

```bash
cd sd-kre
python sd_kre.py --config-name=config_modular env=cartpole sample=4 iteration=3
```

### Configuration Options

Configurable in `config_modular.yaml`:

```yaml
# Component analysis configuration
analyze_components: true          # Enable component analysis
use_component_history: true       # Use historical components to enhance prompts
add_component_feedback: true      # Add component analysis results to feedback

# Counterfactual analysis (experimental, computationally expensive)
enable_counterfactual: false      # Disabled by default

# Component database
max_components_per_task: 20       # Maximum components per task
component_importance_threshold: 0.3 # Importance threshold
```

## How It Works

### 1. Iteration Process
```
Traditional method:
Generate reward function → Train and evaluate → Select best → Next iteration

SD-KRE:
Generate reward function → Train and evaluate → Component analysis → Update database → Enhance prompts → Next iteration
```

### 2. Component Analysis Steps
1. **Component Extraction**: Extract `rew_dict` key-value pairs from reward function code
2. **Importance Calculation**: Calculate correlation between components and performance based on Tensorboard logs
3. **Database Update**: Store component information in JSON database
4. **Prompt Enhancement**: Inject historical component information in the next iteration

### 3. Output Files
In addition to traditional method outputs, also generates:
- `component_db_{task}.json`: Component database
- `component_analysis_iter{num}.json`: Component analysis results per iteration
- Enhanced log information containing component analysis summaries
