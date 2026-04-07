import hydra
import numpy as np
import json
import logging
import matplotlib.pyplot as plt
import os
import re
import subprocess
from pathlib import Path
import shutil
import time
import dashscope
from dashscope import Generation

from utils.misc import *
from utils.file_utils import find_files_with_substring, load_tensorboard_logs
from utils.create_task import create_task
from utils.extract_task_code import *
from utils.component_analyzer import RewardComponentAnalyzer, ComponentDatabase, analyze_reward_function_iteration

SD_KRE_ROOT_DIR = os.getcwd()
ISAAC_ROOT_DIR = f"{SD_KRE_ROOT_DIR}/../isaacgymenvs/isaacgymenvs"

def clean_qwen_code(code_string):
    """Clean Qwen returned code, remove illegal characters and formatting issues"""
    # Note: No need to re-import re here, as it's already imported at the beginning

    # Fix exclamation marks in decorators
    code_string = re.sub(r'@!torch\.jit\.script', '@torch.jit.script', code_string)
    code_string = re.sub(r'@!.*script', '@torch.jit.script', code_string)

    # Fix exclamation marks in variable names
    code_string = re.sub(r'(\w+)!+(\w*)', r'\1\2', code_string)
    code_string = re.sub(r'(\w+)!!+', r'\1', code_string)

    # Fix exclamation marks in numbers
    code_string = re.sub(r'(\d+)!+(\d*)', r'\1\2', code_string)

    # Remove all remaining exclamation marks (except in string literals)
    lines = code_string.split('\n')
    cleaned_lines = []
    for line in lines:
        if '#' in line:
            code_part, comment_part = line.split('#', 1)
            # Only remove exclamation marks in code part
            code_part = re.sub(r'!', '', code_part)
            line = code_part + '#' + comment_part
        elif '"' in line or "'" in line:
            # Handle lines containing strings more carefully
            parts = re.split(r'(".*?"|\'.*?\')', line)
            for i in range(len(parts)):
                if i % 2 == 0:  # Non-string part
                    parts[i] = re.sub(r'!', '', parts[i])
            line = ''.join(parts)
        else:
            line = re.sub(r'!', '', line)
        cleaned_lines.append(line)

    code_string = '\n'.join(cleaned_lines)

    # Remove extra blank lines
    code_string = re.sub(r'\n\s*\n', '\n', code_string)
    code_string = code_string.strip()

    return code_string

def call_qwen_model(model, messages, temperature, n):
    """Call Qwen API"""
    try:
        response = Generation.call(
            model=model,
            messages=messages,
            temperature=temperature,
            top_p=0.8,
            result_format='message',
            n=n
        )

        if response.status_code == 200:
            return response
        else:
            logging.error(f"Qwen API Error: {response.code} - {response.message}")
            return None
    except Exception as e:
        logging.error(f"Qwen API Exception: {e}")
        return None

def parse_qwen_response(response):
    """Parse Qwen API response"""
    responses = []

    if response is None:
        return responses

    if hasattr(response, 'output'):
        if hasattr(response.output, 'choices'):
            # Standard choices format
            for choice in response.output.choices:
                if hasattr(choice, 'message') and hasattr(choice.message, 'content'):
                    responses.append({
                        "message": {
                            "content": choice.message.content
                        }
                    })
                else:
                    # Fallback format
                    content = getattr(choice, 'message', getattr(choice, 'text', str(choice)))
                    responses.append({
                        "message": {
                            "content": content
                        }
                    })
        elif hasattr(response.output, 'text'):
            # Direct text format
            responses.append({
                "message": {
                    "content": response.output.text
                }
            })
    else:
        # Raw response format
        responses.append({
            "message": {
                "content": str(response)
            }
        })

    return responses

@hydra.main(config_path="cfg", config_name="config_modular", version_base="1.1")
def main(cfg):
    workspace_dir = Path.cwd()
    logging.info(f"Workspace: {workspace_dir}")
    logging.info(f"Project Root: {SD_KRE_ROOT_DIR}")

    # Check Qwen API key
    dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")
    if not dashscope.api_key:
        logging.error("Please set the DASHSCOPE_API_KEY environment variable")
        exit(1)
    
    model = cfg.model
    logging.info(f"Using Qwen model: {model}")
    
    # Verify that the model name starts with qwen-
    if not (model.startswith('qwen-') or model.startswith('Qwen')):
                logging.warning(f"Model name '{model}' does not start with 'qwen-', may not be a valid Qwen model")

    task = cfg.env.task
    task_description = cfg.env.description
    suffix = cfg.suffix
    model = cfg.model
    logging.info(f"Using LLM: {model}")
    logging.info("Task: " + task)
    logging.info("Task description: " + task_description)

    env_name = cfg.env.env_name.lower()
    
    # Check which directory the environment file is in
    env_parent = None
    possible_parents = ['isaac', 'dexterity', 'bidex']
    
    for parent in possible_parents:
        parent_path = f'{SD_KRE_ROOT_DIR}/envs/{parent}'
        if os.path.exists(parent_path) and f'{env_name}.py' in os.listdir(parent_path):
            env_parent = parent
            break
    
    if env_parent is None:
        logging.error(f"Environment file {env_name}.py not found in the following directories: {possible_parents}")
        exit(1)
    
    task_file = f'{SD_KRE_ROOT_DIR}/envs/{env_parent}/{env_name}.py'
    task_obs_file = f'{SD_KRE_ROOT_DIR}/envs/{env_parent}/{env_name}_obs.py'
    
    if not os.path.exists(task_obs_file):
        logging.error(f"Observation file {task_obs_file} does not exist")
        exit(1)
        
    shutil.copy(task_obs_file, f"env_init_obs.py")
    task_code_string = file_to_string(task_file)
    task_obs_code_string = file_to_string(task_obs_file)
    output_file = f"{ISAAC_ROOT_DIR}/tasks/{env_name}{suffix.lower()}.py"
    
    # Import environment adapter (delayed import to avoid circular dependencies)
    from utils.env_adapter import EnvAdapter
    
    # Create environment adapter description information without actually creating environment instances
    # Avoid importing environment modules to prevent torch from being imported before isaacgym
    env_adapter = None
    env_attributes_description = "## Environment Attribute Information\n\n"
    
    # Get attribute mapping information directly from EnvAdapter class without importing environment modules
    if env_name in EnvAdapter.ENV_ATTRIBUTE_MAPS:
        env_attributes_description += f"### Attribute mapping for {env_name} environment\n"
        attr_map = EnvAdapter.ENV_ATTRIBUTE_MAPS[env_name]
        for attr_name, (source_attr, indices) in attr_map.items():
            if isinstance(indices, tuple):
                env_attributes_description += f"- **{attr_name}**: Extracted from `{source_attr}[{indices[0]}:{indices[1]}]`\n"
            else:
                env_attributes_description += f"- **{attr_name}**: Extracted from `{source_attr}`\n"
        
        # Add common attributes
        env_attributes_description += "\n### Common attributes available in all environments\n"
        for attr in EnvAdapter.COMMON_ATTRIBUTES:
            env_attributes_description += f"- **{attr}**: Accessed directly via `self.{attr}`\n"
        
        logging.info(f"Environment adapter information prepared, environment: {env_name}")
    else:
        env_attributes_description += f"Attribute mapping information for environment {env_name} not found, please refer to the environment observation file.\n"
        logging.warning(f"Attribute mapping information for environment {env_name} not found")

    # Loading all text prompts
    prompt_dir = f'{SD_KRE_ROOT_DIR}/utils/prompts'
    
    # Load basic prompt templates
    progressive_system_path = f'{prompt_dir}/initial_system_progressive.txt'
    enhanced_system_path = f'{prompt_dir}/initial_system_enhanced.txt'
    basic_system_path = f'{prompt_dir}/initial_system.txt'
    
    # Initially use basic prompts, will adjust based on iteration
    if os.path.exists(basic_system_path):
        initial_system_template = file_to_string(basic_system_path)
        logging.info("Using original system prompt (initial)")
    else:
        logging.error("Basic system prompt file not found")
        exit(1)
    
    code_output_tip = file_to_string(f'{prompt_dir}/code_output_tip.txt')
    code_feedback = file_to_string(f'{prompt_dir}/code_feedback.txt')
    initial_user = file_to_string(f'{prompt_dir}/initial_user.txt')
    reward_signature = file_to_string(f'{prompt_dir}/reward_signature.txt')
    policy_feedback = file_to_string(f'{prompt_dir}/policy_feedback.txt')
    execution_error_feedback = file_to_string(f'{prompt_dir}/execution_error_feedback.txt')
    
    code_output_tip = file_to_string(f'{prompt_dir}/code_output_tip.txt')
    code_feedback = file_to_string(f'{prompt_dir}/code_feedback.txt')
    initial_user = file_to_string(f'{prompt_dir}/initial_user.txt')
    reward_signature = file_to_string(f'{prompt_dir}/reward_signature.txt')
    policy_feedback = file_to_string(f'{prompt_dir}/policy_feedback.txt')
    execution_error_feedback = file_to_string(f'{prompt_dir}/execution_error_feedback.txt')

    # Enhance initial system prompt with environment attribute information
    enhanced_reward_signature = reward_signature + "\n\n" + env_attributes_description
    
    # Initial component history context (empty, will be updated in iterations)
    component_history_context = "No historical component information available. This is the first iteration, please create modular reward functions."
    
    # Safely format system prompt to avoid misinterpretation of curly braces in component_history_context
    # First replace task_reward_signature_string
    initial_system = initial_system_template.replace(
        "{task_reward_signature_string}", 
        enhanced_reward_signature
    )
    
    # Then replace component_history_context using a safer method
    # Avoid misinterpretation of curly braces in component_history_context as format fields
    initial_system = initial_system.replace(
        "{component_history_context}", 
        component_history_context
    )
    
    initial_system = initial_system + code_output_tip
    
    # Enhance initial user prompt with more detailed environment information
    enhanced_task_obs_code_string = task_obs_code_string + "\n\n" + env_attributes_description
    initial_user = initial_user.format(task_obs_code_string=enhanced_task_obs_code_string, task_description=task_description)
    
    messages = [{"role": "system", "content": initial_system}, {"role": "user", "content": initial_user}]

    task_code_string = task_code_string.replace(task, task + suffix)
    # Create Task YAML files
    create_task(ISAAC_ROOT_DIR, cfg.env.task, cfg.env.env_name, suffix)

    DUMMY_FAILURE = -10000.
    max_successes = []
    max_successes_reward_correlation = []
    execute_rates = []
    best_code_paths = []
    max_success_overall = DUMMY_FAILURE
    max_success_reward_correlation_overall = DUMMY_FAILURE
    max_reward_code_path = None

    # Initialize component database
    component_db = ComponentDatabase(f"component_db_{task}{suffix}.json")
    logging.info("Component database initialization completed")
    
    # SD-KRE generation loop
    for iter in range(cfg.iteration):
        # Determine which prompt to use based on iteration (progressive modular)
        progressive_guidance = ""
        if iter == 0 and cfg.get("progressive_modular", True):
            # Round 0: Simplified prompt, only basic modularity required
            progressive_guidance = """## Round 1: Basic Modular Design

This is the first iteration, please focus on creating a simple but effective reward function:
1. **Basic Modular Structure**: Decompose the reward function into 2-4 clear components
2. **Component Naming**: Use descriptive names for each component
3. **Component Output**: Return total reward and component dictionary
4. **Simple and Effective**: Prioritize reward function effectiveness over complex modular structure

Example structure:
```python
def compute_reward(...):
    # Component 1: Main objective reward
    main_reward = ...
    
    # Component 2: Auxiliary penalty
    penalty = ...
    
    # Total reward
    total_reward = main_reward + penalty
    
    # Component dictionary
    rew_dict = {
        "main_reward": main_reward,
        "penalty": penalty
    }
    
    return total_reward, rew_dict
```"""
            if os.path.exists(progressive_system_path):
                current_system_template = file_to_string(progressive_system_path)
                logging.info("Using progressive modular prompt (Round 0: Basic modular)")
            else:
                current_system_template = initial_system_template
                logging.info("Using original system prompt (Round 0)")
        elif iter == 1 and cfg.get("progressive_modular", True):
            # Round 1: Medium modularity
            progressive_guidance = """## Round 2: Medium Modular Design

Based on the previous round's results, now design a more refined modular reward function:
1. **Component Refinement**: Decompose the reward function into 3-5 more specific components
2. **Component Balance**: Ensure components are within reasonable ranges (-1 to 1 or 0 to 1)
3. **Historical Reference**: Reference historical components but don't overly restrict innovation
4. **Temperature Parameters**: Add temperature parameters for each transformation component

Example structure:
```python
def compute_reward(...):
    # Temperature parameters
    temp1 = 1.0
    temp2 = 1.0
    
    # Component 1: Main objective reward (using temperature parameter)
    main_reward = torch.exp(-temp1 * torch.abs(error))
    
    # Component 2: Velocity penalty
    velocity_penalty = -torch.exp(temp2 * torch.abs(velocity))
    
    # Component 3: Boundary penalty
    boundary_penalty = -torch.square(position) if abs(position) > threshold else 0
    
    # Total reward
    total_reward = main_reward + velocity_penalty + boundary_penalty
    
    # Component dictionary
    rew_dict = {
        "main_reward": main_reward,
        "velocity_penalty": velocity_penalty,
        "boundary_penalty": boundary_penalty
    }
    
    return total_reward, rew_dict
```"""
            if os.path.exists(progressive_system_path):
                current_system_template = file_to_string(progressive_system_path)
                logging.info("Using progressive modular prompt (Round 1: Medium modular)")
            else:
                current_system_template = file_to_string(enhanced_system_path) if os.path.exists(enhanced_system_path) else initial_system_template
                logging.info("Using enhanced system prompt (Round 1)")
        else:
            # Round 2 and beyond: Full modularity
            progressive_guidance = """## Full Modular Design

Based on experience from previous rounds, now design a complete modular reward function:
1. **Complete Modularity**: Design 4-6 independent, well-defined components
2. **Component Optimization**: Optimize component design and temperature parameters based on historical feedback
3. **Historical Component Reuse**: Reference historical high-value components, appropriately reuse validated effective patterns
4. **Component Normalization**: Ensure all components are within reasonable ranges
5. **Component Analysis**: The returned component dictionary will be used to analyze the importance of each component

Design principles:
- Each component should have a clear purpose and descriptive name
- Use appropriate activation functions (sigmoid, tanh, exp) to limit component ranges
- Avoid numerical instability (e.g., division by zero, extreme values)
- Test edge cases in your mind"""
            if os.path.exists(enhanced_system_path):
                current_system_template = file_to_string(enhanced_system_path)
                logging.info("Using enhanced system prompt (Full modular)")
            else:
                current_system_template = initial_system_template
                logging.info("Using original system prompt")
        
        # Update system prompt
        current_system = current_system_template.replace(
            "{task_reward_signature_string}", 
            enhanced_reward_signature
        ).replace(
            "{component_history_context}", 
            component_history_context
        )
        
        # If it's a progressive prompt, add progressive guidance
        if progressive_guidance and "{progressive_guidance}" in current_system:
            current_system = current_system.replace(
                "{progressive_guidance}",
                progressive_guidance
            )
        
        current_system = current_system + code_output_tip
        
        # Update system prompt in messages
        if len(messages) >= 1:
            messages[0] = {"role": "system", "content": current_system}
        
        # Get SD-KRE response
        responses = []
        response_cur = None
        total_samples = 0
        total_token = 0
        total_completion_token = 0
        chunk_size = min(cfg.sample, 4)  # Qwen建议较小的chunk_size

        logging.info(f"Iteration {iter}: Generating {cfg.sample} samples with {cfg.model}")
        
        # If there is historical component information, enhance the prompt
        if iter > 0 and cfg.get("use_component_history", True):
            relevant_components = component_db.get_relevant_components(task_description, top_k=3)
            if relevant_components:
                component_context = "\n\n## Historical High-Value Reward Component Reference:\n"
                for comp_name, comp_info in relevant_components:
                    if comp_info.get("importance_scores"):
                        avg_importance = np.mean(comp_info["importance_scores"])
                        component_context += f"- **{comp_name}**: Average importance {avg_importance:.2f}\n"
                        if comp_info.get("code_snippets"):
                            # Take the latest code snippet
                            latest_snippet = comp_info["code_snippets"][-1]
                            # Simplify display, keep key parts
                            snippet_lines = latest_snippet.split('\n')
                            simplified_snippet = ""
                            for line in snippet_lines[:3]:  # Only take the first 3 lines
                                if len(line.strip()) > 0:
                                    simplified_snippet += line.strip()[:80] + "...\n"
                            if simplified_snippet:
                                component_context += f"  Code example:\n```python\n{simplified_snippet}```\n"
                
                # Safely reformat system prompt with updated component history
                updated_system = initial_system_template.replace(
                    "{task_reward_signature_string}", 
                    enhanced_reward_signature
                ).replace(
                    "{component_history_context}", 
                    component_context
                ) + code_output_tip
                
                if len(messages) >= 2:
                    messages[0] = {"role": "system", "content": updated_system}
                logging.info(f"Iteration {iter}: Added {len(relevant_components)} historical components to prompt")

        while True:
            if total_samples >= cfg.sample:
                break
            for attempt in range(1000):
                try:
                    response_cur = call_qwen_model(
                        model=model,
                        messages=messages,
                        temperature=cfg.temperature,
                        n=chunk_size
                    )

                    if response_cur is not None:
                        batch_responses = parse_qwen_response(response_cur)
                        responses.extend(batch_responses)
                        total_samples += len(batch_responses)

                        # Record token usage
                        if hasattr(response_cur, 'usage'):
                            usage = response_cur.usage
                            prompt_tokens = getattr(usage, 'input_tokens', 0)
                            completion_tokens = getattr(usage, 'output_tokens', 0)
                            total_completion_token += completion_tokens
                            total_token += prompt_tokens + completion_tokens

                        break
                    else:
                        raise Exception("Qwen API call failed")

                except Exception as e:
                    if attempt >= 10:
                        chunk_size = max(int(chunk_size / 2), 1)
                        print("Current Chunk Size", chunk_size)
                    logging.info(f"Attempt {attempt + 1} failed with error: {e}")
                    time.sleep(1)

            if len(responses) == 0:
                logging.info("Code terminated due to too many failed attempts!")
                exit()

        if cfg.sample == 1:
            logging.info(f"Iteration {iter}: Qwen Output:\n " + responses[0]["message"]["content"] + "\n")

        # Logging Token Information
        logging.info(f"Iteration {iter}: Completion Tokens: {total_completion_token}, Total Tokens: {total_token}")

        code_runs = []
        rl_runs = []
        for response_id in range(min(len(responses), cfg.sample)):  # Ensure not exceeding response count
            # Get response content
            response_data = responses[response_id]
            if "message" in response_data and "content" in response_data["message"]:
                response_cur = response_data["message"]["content"]
            else:
                response_cur = str(response_data)

            logging.info(f"Iteration {iter}: Processing Code Run {response_id}")
            # Save original response for debugging
            with open(f"raw_response_iter{iter}_run{response_id}.txt", 'w') as f:
                f.write(response_cur)

            logging.info(f"Code preview: {clean_qwen_code(response_cur)[:200]}...")

            # Regex patterns to extract python code enclosed in GPT response
            patterns = [
                r'```python(.*?)```',
                r'```(.*?)```',
                r'"""(.*?)"""',
                r'""(.*?)""',
                r'"(.*?)"',
            ]

            code_string = None
            for pattern in patterns:
                code_match = re.search(pattern, response_cur, re.DOTALL)
                if code_match is not None:
                    code_string = code_match.group(1).strip()
                    break

            # If no code block found, try using the entire response as code
            if code_string is None:
                code_string = response_cur
                logging.info("No code block found, using entire response as code")

            # Clean Qwen returned code
            code_string = clean_qwen_code(code_string)
            logging.info(f"Cleaned code preview: {code_string[:200]}...")

            # Remove unnecessary imports and find function definition
            lines = code_string.split("\n")
            for i, line in enumerate(lines):
                if line.strip().startswith("def "):
                    code_string = "\n".join(lines[i:])
                    break

            logging.info(f"Extracted code preview: {code_string[:200]}...")  # Debug information

            # Add the SD-KRE Reward Signature to the environment code
            try:
                gpt_reward_signature, input_lst = get_function_signature(code_string)
                logging.info(f"Successfully parsed function signature: {gpt_reward_signature}")
                
                # Validate reward function signature (if environment adapter is available)
                if 'env_adapter' in locals() and env_adapter is not None:
                    try:
                        # Extract parameters from function signature
                        # Note: re is already imported at the beginning, no need to re-import
                        params = re.findall(r'self\.(\w+)', gpt_reward_signature)
                        if params:
                            logging.info(f"Validating parameters: {params}")
                            # More detailed validation logic can be added here
                            # For example: check if parameters are in the environment adapter's attribute mapping
                    except Exception as e:
                        logging.warning(f"Parameter validation failed: {e}")
                        
            except Exception as e:
                logging.info(f"Iteration {iter}: Code Run {response_id} cannot parse function signature! Error: {e}")
                # Save original response for debugging
                with open(f"debug_response_iter{iter}_run{response_id}.txt", 'w') as f:
                    f.write(response_cur)
                continue

            code_runs.append(code_string)
            reward_signature = [
                f"self.rew_buf[:], self.rew_dict = {gpt_reward_signature}",
                f"self.extras['gpt_reward'] = self.rew_buf.mean()",
                f"for rew_state in self.rew_dict: self.extras[rew_state] = self.rew_dict[rew_state].mean()",
            ]
            indent = " " * 8
            reward_signature = "\n".join([indent + line for line in reward_signature])
            if "def compute_reward(self)" in task_code_string:
                task_code_string_iter = task_code_string.replace("def compute_reward(self):", "def compute_reward(self):\n" + reward_signature)
            elif "def compute_reward(self, actions)" in task_code_string:
                task_code_string_iter = task_code_string.replace("def compute_reward(self, actions):", "def compute_reward(self, actions):\n" + reward_signature)
            else:
                raise NotImplementedError

            # Save the new environment code when the output contains valid code string!
            with open(output_file, 'w') as file:
                file.writelines(task_code_string_iter + '\n')
                file.writelines("from typing import Tuple, Dict" + '\n')
                file.writelines("import math" + '\n')
                file.writelines("import torch" + '\n')
                file.writelines("from torch import Tensor" + '\n')
                if "@torch.jit.script" not in code_string:
                    code_string = "@torch.jit.script\n" + code_string
                file.writelines(code_string + '\n')

            with open(f"env_iter{iter}_response{response_id}_rewardonly.py", 'w') as file:
                file.writelines(code_string + '\n')

            # Copy the generated environment code to hydra output directory for bookkeeping
            shutil.copy(output_file, f"env_iter{iter}_response{response_id}.py")

            # Find the freest GPU to run GPU-accelerated RL
            set_freest_gpu()
            
            # Execute the python file with flags
            rl_filepath = f"env_iter{iter}_response{response_id}.txt"
            with open(rl_filepath, 'w') as f:
                # Dynamically adjust training steps based on environment name
                # Shadow Hand environments require more training steps to converge
                env_name_lower = task.lower()
                # Check for various possible Shadow Hand environment name formats
                if 'shadowhand' in env_name_lower or 'shadow_hand' in env_name_lower:
                    # Shadow Hand environment: 10000 steps (3.3x the original 3000 steps)
                    actual_max_iterations = 10000
                    logging.info(f"Shadow Hand environment detected ({task}), using {actual_max_iterations} training steps")
                else:
                    # Other environments: keep original configuration (3000 steps)
                    actual_max_iterations = cfg.max_iterations
                
                process = subprocess.Popen(['python', '-u', f'{ISAAC_ROOT_DIR}/train.py',
                                            'hydra/output=subprocess',
                                            f'task={task}{suffix}', f'wandb_activate={cfg.use_wandb}',
                                            f'wandb_entity={cfg.wandb_username}', f'wandb_project={cfg.wandb_project}',
                                            f'headless={not cfg.capture_video}', f'capture_video={cfg.capture_video}', 'force_render=False',
                                            f'max_iterations={actual_max_iterations}'],
                                            stdout=f, stderr=f)
            block_until_training(rl_filepath, log_status=True, iter_num=iter, response_id=response_id)
            rl_runs.append(process)
        
        # Gather RL training results and construct reward reflection
        code_feedbacks = []
        contents = []
        successes = []
        reward_correlations = []
        code_paths = []
        
        exec_success = False 
        for response_id, (code_run, rl_run) in enumerate(zip(code_runs, rl_runs)):
            rl_run.communicate()
            rl_filepath = f"env_iter{iter}_response{response_id}.txt"
            code_paths.append(f"env_iter{iter}_response{response_id}.py")
            try:
                with open(rl_filepath, 'r') as f:
                    stdout_str = f.read() 
            except: 
                content = execution_error_feedback.format(traceback_msg="Code Run cannot be executed due to function signature error! Please re-write an entirely new reward function!")
                content += code_output_tip
                contents.append(content) 
                successes.append(DUMMY_FAILURE)
                reward_correlations.append(DUMMY_FAILURE)
                continue

            content = ''
            traceback_msg = filter_traceback(stdout_str)

            if traceback_msg == '':
                # If RL execution has no error, provide policy statistics feedback
                exec_success = True
                lines = stdout_str.split('\n')
                for i, line in enumerate(lines):
                    if line.startswith('Tensorboard Directory:'):
                        break 
                tensorboard_logdir = line.split(':')[-1].strip() 
                tensorboard_logs = load_tensorboard_logs(tensorboard_logdir)
                max_iterations = np.array(tensorboard_logs['gt_reward']).shape[0]
                epoch_freq = max(int(max_iterations // 10), 1)
                
                content += policy_feedback.format(epoch_freq=epoch_freq)
                
                # Compute Correlation between Human-Engineered and GPT Rewards
                if "gt_reward" in tensorboard_logs and "gpt_reward" in tensorboard_logs:
                    gt_reward = np.array(tensorboard_logs["gt_reward"])
                    gpt_reward = np.array(tensorboard_logs["gpt_reward"])
                    reward_correlation = np.corrcoef(gt_reward, gpt_reward)[0, 1]
                    reward_correlations.append(reward_correlation)

                # Add reward components log to the feedback
                for metric in tensorboard_logs:
                    if "/" not in metric:
                        metric_cur = ['{:.2f}'.format(x) for x in tensorboard_logs[metric][::epoch_freq]]
                        metric_cur_max = max(tensorboard_logs[metric])
                        metric_cur_mean = sum(tensorboard_logs[metric]) / len(tensorboard_logs[metric])
                        if "consecutive_successes" == metric:
                            successes.append(metric_cur_max)
                        metric_cur_min = min(tensorboard_logs[metric])
                        if metric != "gt_reward" and metric != "gpt_reward":
                            if metric != "consecutive_successes":
                                metric_name = metric 
                            else:
                                metric_name = "task_score"
                            content += f"{metric_name}: {metric_cur}, Max: {metric_cur_max:.2f}, Mean: {metric_cur_mean:.2f}, Min: {metric_cur_min:.2f} \n"                    
                        else:
                            # Provide ground-truth score when success rate not applicable
                            if "consecutive_successes" not in tensorboard_logs:
                                content += f"ground-truth score: {metric_cur}, Max: {metric_cur_max:.2f}, Mean: {metric_cur_mean:.2f}, Min: {metric_cur_min:.2f} \n"                    
                code_feedbacks.append(code_feedback)
                content += code_feedback  
            else:
                # Otherwise, provide execution traceback error feedback
                successes.append(DUMMY_FAILURE)
                reward_correlations.append(DUMMY_FAILURE)
                content += execution_error_feedback.format(traceback_msg=traceback_msg)

            content += code_output_tip
            contents.append(content) 
        
        # Repeat the iteration if all code generation failed
        if not exec_success and cfg.sample != 1:
            execute_rates.append(0.)
            max_successes.append(DUMMY_FAILURE)
            max_successes_reward_correlation.append(DUMMY_FAILURE)
            best_code_paths.append(None)
            logging.info("All code generation failed! Repeat this iteration from the current message checkpoint!")
            continue

        # Select the best code sample based on the success rate
        best_sample_idx = np.argmax(np.array(successes))
        best_content = contents[best_sample_idx]
            
        max_success = successes[best_sample_idx]
        max_success_reward_correlation = reward_correlations[best_sample_idx]
        execute_rate = np.sum(np.array(successes) >= 0.) / cfg.sample

        # Update the best SD-KRE Output
        if max_success > max_success_overall:
            max_success_overall = max_success
            max_success_reward_correlation_overall = max_success_reward_correlation
            max_reward_code_path = code_paths[best_sample_idx]

        execute_rates.append(execute_rate)
        max_successes.append(max_success)
        max_successes_reward_correlation.append(max_success_reward_correlation)
        best_code_paths.append(code_paths[best_sample_idx])

        logging.info(f"Iteration {iter}: Max Success: {max_success}, Execute Rate: {execute_rate}, Max Success Reward Correlation: {max_success_reward_correlation}")
        logging.info(f"Iteration {iter}: Best Generation ID: {best_sample_idx}")
        logging.info(f"Iteration {iter}: GPT Output Content:\n" +  responses[best_sample_idx]["message"]["content"] + "\n")
        logging.info(f"Iteration {iter}: User Content:\n" + best_content + "\n")
        
        # Analyze components of the best reward function
        if exec_success and cfg.get("analyze_components", True):
            try:
                best_code_path = code_paths[best_sample_idx]
                tensorboard_logdir = None
                
                # Extract Tensorboard log directory from the best response
                best_rl_filepath = f"env_iter{iter}_response{best_sample_idx}.txt"
                if os.path.exists(best_rl_filepath):
                    with open(best_rl_filepath, 'r') as f:
                        stdout_str = f.read()
                    lines = stdout_str.split('\n')
                    for line in lines:
                        if line.startswith('Tensorboard Directory:'):
                            tensorboard_logdir = line.split(':')[-1].strip()
                            break
                
                if tensorboard_logdir and os.path.exists(tensorboard_logdir):
                    tensorboard_logs = load_tensorboard_logs(tensorboard_logdir)
                    
                    # Analyze reward function components
                    analysis_result = analyze_reward_function_iteration(
                        iter_num=iter,
                        best_code_path=best_code_path,
                        tensorboard_logs=tensorboard_logs,
                        task_name=task
                    )
                    
                    if analysis_result["success"]:
                        logging.info(f"Iteration {iter}: Successfully analyzed {analysis_result['components_found']} reward components")
                        
                        # Update component database
                        for comp_detail in analysis_result["component_details"]:
                            component_db.update_component(
                                task_name=task,
                                component_name=comp_detail["name"],
                                component_info={
                                    "importance_score": comp_detail["importance_score"],
                                    "code_snippet": comp_detail["full_snippet"],
                                    "timestamp": comp_detail["timestamp"]
                                }
                            )
                        
                        # Save component analysis results
                        analysis_file = f"component_analysis_iter{iter}.json"
                        with open(analysis_file, 'w') as f:
                            json.dump(analysis_result, f, indent=2)
                        logging.info(f"Component analysis results saved to {analysis_file}")
                        
                        # Record database summary
                        db_summary = component_db.get_component_summary()
                        logging.info(f"Component database status:\n{db_summary}")
                        
                        # Add component analysis results to feedback (optional)
                        if cfg.get("add_component_feedback", True):
                            component_feedback = "\n\n## Reward Component Analysis Results:\n"
                            for comp_detail in analysis_result["component_details"]:
                                component_feedback += f"- {comp_detail['name']}: Importance score {comp_detail['importance_score']:.2f}\n"
                            best_content += component_feedback
                    else:
                        logging.warning(f"Iteration {iter}: Component analysis failed: {analysis_result.get('message', 'Unknown error')}")
                else:
                    logging.warning(f"Iteration {iter}: Tensorboard log directory not found, skipping component analysis")
                    
            except Exception as e:
                logging.error(f"Iteration {iter}: Error during component analysis: {e}", exc_info=True)
            
        # Plot the success rate
        fig, axs = plt.subplots(2, figsize=(6, 6))
        fig.suptitle(f'{cfg.env.task}')

        x_axis = np.arange(len(max_successes))

        axs[0].plot(x_axis, np.array(max_successes))
        axs[0].set_title("Max Success")
        axs[0].set_xlabel("Iteration")

        axs[1].plot(x_axis, np.array(execute_rates))
        axs[1].set_title("Execute Rate")
        axs[1].set_xlabel("Iteration")

        fig.tight_layout(pad=3.0)
        plt.savefig('summary.png')
        np.savez('summary.npz', max_successes=max_successes, execute_rates=execute_rates, best_code_paths=best_code_paths, max_successes_reward_correlation=max_successes_reward_correlation)

        if len(messages) == 2:
            messages += [{"role": "assistant", "content": responses[best_sample_idx]["message"]["content"]}]
            messages += [{"role": "user", "content": best_content}]
        else:
            assert len(messages) == 4
            messages[-2] = {"role": "assistant", "content": responses[best_sample_idx]["message"]["content"]}
            messages[-1] = {"role": "user", "content": best_content}
        
        # Save updated messages (including possible component feedback)
        with open('messages.json', 'w') as file:
            json.dump(messages, file, indent=4)

        # Save dictionary as JSON file
        with open('messages.json', 'w') as file:
            json.dump(messages, file, indent=4)
    
    # Evaluate the best reward code many times
    if max_reward_code_path is None: 
        logging.info("All iterations of code generation failed, aborting...")
        logging.info("Please double check the output env_iter*_response*.txt files for repeating errors!")
        exit()
    logging.info(f"Task: {task}, Max Training Success {max_success_overall}, Correlation {max_success_reward_correlation_overall}, Best Reward Code Path: {max_reward_code_path}")
    logging.info(f"Evaluating best reward code {cfg.num_eval} times")
    shutil.copy(max_reward_code_path, output_file)
    
    eval_runs = []
    for i in range(cfg.num_eval):
        set_freest_gpu()
        
        # Dynamically adjust final evaluation training steps based on environment name
        env_name_lower = task.lower()
        # Check for various possible Shadow Hand environment name formats
        if 'shadowhand' in env_name_lower or 'shadow_hand' in env_name_lower:
            # Shadow Hand environment: 15000 steps (3x the original 5000 steps)
            actual_final_max_iterations = 15000
            logging.info(f"Shadow Hand environment final evaluation ({task}), using {actual_final_max_iterations} training steps")
        else:
            # Other environments: keep original configuration (5000 steps)
            actual_final_max_iterations = cfg.final_max_iterations
        
        # Execute the python file with flags
        rl_filepath = f"reward_code_eval{i}.txt"
        with open(rl_filepath, 'w') as f:
            process = subprocess.Popen(['python', '-u', f'{ISAAC_ROOT_DIR}/train.py',
                                        'hydra/output=subprocess',
                                        f'task={task}{suffix}', f'wandb_activate={cfg.use_wandb}',
                                        f'wandb_entity={cfg.wandb_username}', f'wandb_project={cfg.wandb_project}',
                                        f'headless={not cfg.capture_video}', f'capture_video={cfg.capture_video}', 'force_render=False', f'seed={i}',
                                        f'max_iterations={actual_final_max_iterations}'],
                                        stdout=f, stderr=f)

        block_until_training(rl_filepath)
        eval_runs.append(process)

    reward_code_final_successes = []
    reward_code_correlations_final = []
    for i, rl_run in enumerate(eval_runs):
        rl_run.communicate()
        rl_filepath = f"reward_code_eval{i}.txt"
        with open(rl_filepath, 'r') as f:
            stdout_str = f.read() 
        lines = stdout_str.split('\n')
        for i, line in enumerate(lines):
            if line.startswith('Tensorboard Directory:'):
                break 
        tensorboard_logdir = line.split(':')[-1].strip() 
        tensorboard_logs = load_tensorboard_logs(tensorboard_logdir)
        max_success = max(tensorboard_logs['consecutive_successes'])
        reward_code_final_successes.append(max_success)

        if "gt_reward" in tensorboard_logs and "gpt_reward" in tensorboard_logs:
            gt_reward = np.array(tensorboard_logs["gt_reward"])
            gpt_reward = np.array(tensorboard_logs["gpt_reward"])
            reward_correlation = np.corrcoef(gt_reward, gpt_reward)[0, 1]
            reward_code_correlations_final.append(reward_correlation)

    logging.info(f"Final Success Mean: {np.mean(reward_code_final_successes)}, Std: {np.std(reward_code_final_successes)}, Raw: {reward_code_final_successes}")
    logging.info(f"Final Correlation Mean: {np.mean(reward_code_correlations_final)}, Std: {np.std(reward_code_correlations_final)}, Raw: {reward_code_correlations_final}")
    np.savez('final_eval.npz', reward_code_final_successes=reward_code_final_successes, reward_code_correlations_final=reward_code_correlations_final)

if __name__ == "__main__":
    main()
