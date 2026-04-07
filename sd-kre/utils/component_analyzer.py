"""
Component Analyzer - For analyzing reward components in Eureka-generated reward functions
Based on existing rew_dict architecture, avoiding complex AST parsing
"""

import re
import ast
import json
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
import logging

logger = logging.getLogger(__name__)


class RewardComponentAnalyzer:
    """Reward Component Analyzer"""
    
    def __init__(self):
        self.components_cache = {}  # File path -> component information cache
        
    def extract_components_from_code(self, code: str) -> Dict[str, str]:
        """
        Extract components from reward function code
        
        Args:
            code: Reward function code string
            
        Returns:
            Dict[component name, component code snippet]
        """
        components = {}
        
        try:
            # Method 1: Find rew_dict keys in return statement
            return_match = re.search(r'return\s+\{([^}]+)\}', code, re.DOTALL)
            if return_match:
                dict_content = return_match.group(1)
                # Extract key-value pairs
                lines = dict_content.strip().split('\n')
                for line in lines:
                    line = line.strip().rstrip(',')
                    if ':' in line:
                        key_part, value_part = line.split(':', 1)
                        key = key_part.strip().strip('"\'')
                        # Simplify value part, take only first 100 characters
                        components[key] = value_part.strip()[:100] + "..."
            
            # Method 2: Find rew_dict assignment
            if not components:
                dict_match = re.search(r'rew_dict\s*=\s*\{([^}]+)\}', code, re.DOTALL)
                if dict_match:
                    dict_content = dict_match.group(1)
                    lines = dict_content.strip().split('\n')
                    for line in lines:
                        line = line.strip().rstrip(',')
                        if ':' in line:
                            key_part, value_part = line.split(':', 1)
                            key = key_part.strip().strip('"\'')
                            components[key] = value_part.strip()[:100] + "..."
            
            # Method 3: Find all variable assignments, try to identify components
            if not components:
                lines = code.split('\n')
                for i, line in enumerate(lines):
                    line = line.strip()
                    # Find assignments like reward_xxx =
                    if line.startswith('reward_') and '=' in line:
                        var_name = line.split('=')[0].strip()
                        if var_name.startswith('reward_'):
                            comp_name = var_name.replace('reward_', '')
                            # Try to find complete assignment (may span multiple lines)
                            component_code = line
                            j = i + 1
                            while j < len(lines) and lines[j].startswith('    '):
                                component_code += '\n' + lines[j]
                                j += 1
                            components[comp_name] = component_code[:150] + "..."
            
            logger.info(f"Extracted {len(components)} components from code: {list(components.keys())}")
            
        except Exception as e:
            logger.error(f"Error extracting components: {e}")
            
        return components
    
    def analyze_component_importance(self, tensorboard_logs: Dict[str, List[float]], 
                                   component_names: List[str]) -> Dict[str, float]:
        """
        Analyze component importance (improved version: multi-dimensional evaluation)
        
        Args:
            tensorboard_logs: Tensorboard log data
            component_names: List of component names
            
        Returns:
            Dict[component name, importance score]
        """
        importance_scores = {}
        
        try:
            # Check if performance metrics exist
            if 'consecutive_successes' not in tensorboard_logs:
                logger.warning("consecutive_successes metric not found in Tensorboard logs")
                return {name: 0.5 for name in component_names}  # Return default value
            
            performance = np.array(tensorboard_logs['consecutive_successes'])
            
            for comp_name in component_names:
                # Check if there are logs for this component
                if comp_name in tensorboard_logs:
                    comp_values = np.array(tensorboard_logs[comp_name])
                    
                    # Multi-dimensional evaluation
                    dimension_scores = []
                    
                    # Dimension 1: Correlation with performance
                    if len(performance) > 1 and len(comp_values) > 1:
                        try:
                            correlation = np.corrcoef(performance, comp_values)[0, 1]
                            # Correlation score: larger absolute value is better
                            corr_score = abs(correlation)
                            dimension_scores.append(("correlation", corr_score))
                        except:
                            dimension_scores.append(("correlation", 0.0))
                    
                    # Dimension 2: Component value stability (variance)
                    if len(comp_values) > 1:
                        variance = np.var(comp_values)
                        # Stability score: moderate variance is best (neither constant nor noise)
                        if variance == 0:
                            stability_score = 0.3  # Constant component, possibly ineffective
                        elif variance > 100:  # Assuming variance is too large
                            stability_score = 0.4  # Possibly numerically unstable
                        else:
                            stability_score = 0.7  # Moderate variance
                        dimension_scores.append(("stability", stability_score))
                    
                    # Dimension 3: Component value range
                    value_range = np.max(comp_values) - np.min(comp_values)
                    if value_range > 0:
                        # Range score: moderate is best (neither too small nor too large)
                        if value_range < 0.1:
                            range_score = 0.3  # Range too small, possibly ineffective
                        elif value_range > 100:
                            range_score = 0.4  # Range too large, possibly numerically unstable
                        else:
                            range_score = 0.7  # Moderate range
                        dimension_scores.append(("range", range_score))
                    
                    # Dimension 4: Component value trend (monotonicity)
                    if len(comp_values) > 2:
                        # Calculate simple trend: whether later average is higher than earlier
                        mid_point = len(comp_values) // 2
                        early_mean = np.mean(comp_values[:mid_point])
                        late_mean = np.mean(comp_values[mid_point:])
                        if late_mean > early_mean:
                            trend_score = 0.8  # Rising trend, possibly beneficial
                        elif late_mean < early_mean:
                            trend_score = 0.3  # Declining trend, possibly harmful
                        else:
                            trend_score = 0.5  # No trend
                        dimension_scores.append(("trend", trend_score))
                    
                    # Calculate comprehensive score
                    if dimension_scores:
                        # Weighted average: correlation has highest weight
                        weights = {"correlation": 0.4, "stability": 0.2, 
                                 "range": 0.2, "trend": 0.2}
                        total_weight = 0
                        weighted_sum = 0
                        for dim_name, score in dimension_scores:
                            if dim_name in weights:
                                weighted_sum += score * weights[dim_name]
                                total_weight += weights[dim_name]
                        
                        if total_weight > 0:
                            final_score = weighted_sum / total_weight
                        else:
                            final_score = 0.5
                    else:
                        final_score = 0.5
                    
                    importance_scores[comp_name] = max(0.0, min(1.0, final_score))
                    
                else:
                    # If no logs for this component, give default value
                    importance_scores[comp_name] = 0.5
            
            logger.info(f"Calculated component importance scores: {importance_scores}")
            
        except Exception as e:
            logger.error(f"Error analyzing component importance: {e}")
            # Return default values
            importance_scores = {name: 0.5 for name in component_names}
        
        return importance_scores
    
    def extract_component_code_snippets(self, full_code: str, component_names: List[str]) -> Dict[str, str]:
        """
        Extract complete code snippets for each component
        
        Args:
            full_code: Complete reward function code
            component_names: List of component names
            
        Returns:
            Dict[component name, code snippet]
        """
        snippets = {}
        
        try:
            # Split code into lines
            lines = full_code.split('\n')
            
            for comp_name in component_names:
                snippet_lines = []
                in_snippet = False
                indent_level = None
                
                # Find component-related code
                for i, line in enumerate(lines):
                    # Check if line contains component name (in comments, strings, or variable names)
                    if comp_name in line and not line.strip().startswith('#'):
                        # Check if it's an assignment statement
                        if '=' in line and (f'reward_{comp_name}' in line or 
                                          f'"{comp_name}"' in line or 
                                          f"'{comp_name}'" in line):
                            in_snippet = True
                            indent_level = len(line) - len(line.lstrip())
                            snippet_lines.append(line)
                        # Or a dictionary key
                        elif f'"{comp_name}":' in line or f"'{comp_name}':" in line:
                            in_snippet = True
                            indent_level = len(line) - len(line.lstrip())
                            snippet_lines.append(line)
                    elif in_snippet:
                        # Check if still at the same indentation level
                        current_indent = len(line) - len(line.lstrip())
                        if current_indent > indent_level:
                            snippet_lines.append(line)
                        else:
                            in_snippet = False
                
                if snippet_lines:
                    snippets[comp_name] = '\n'.join(snippet_lines)
                else:
                    snippets[comp_name] = f"# Code for component {comp_name} not found separately"
            
        except Exception as e:
            logger.error(f"Error extracting code snippets: {e}")
        
        return snippets


class ComponentDatabase:
    """Component Database"""
    
    def __init__(self, db_path: str = "component_database.json"):
        self.db_path = db_path
        self.components = self.load_database()
    
    def load_database(self) -> Dict[str, Any]:
        """Load database"""
        try:
            with open(self.db_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            return {
                "components": {},  # Component name -> component information
                "tasks": {},       # Task name -> components used
                "statistics": {    # Statistics
                    "total_components": 0,
                    "total_tasks": 0,
                    "update_count": 0
                }
            }
    
    def save_database(self):
        """Save database"""
        try:
            with open(self.db_path, 'w') as f:
                json.dump(self.components, f, indent=2)
            logger.info(f"Component database saved to {self.db_path}")
        except Exception as e:
            logger.error(f"Error saving database: {e}")
    
    def update_component(self, task_name: str, component_name: str, 
                        component_info: Dict[str, Any]):
        """Update component information"""
        if "components" not in self.components:
            self.components["components"] = {}
        
        if component_name not in self.components["components"]:
            self.components["components"][component_name] = {
                "code_snippets": [],
                "importance_scores": [],
                "used_in_tasks": [],
                "first_seen": component_info.get("timestamp", ""),
                "last_updated": component_info.get("timestamp", "")
            }
        
        comp_entry = self.components["components"][component_name]
        
        # Add code snippet (if different)
        new_snippet = component_info.get("code_snippet", "")
        if new_snippet and new_snippet not in comp_entry["code_snippets"]:
            comp_entry["code_snippets"].append(new_snippet)
        
        # Add importance score
        importance = component_info.get("importance_score", 0.5)
        comp_entry["importance_scores"].append(importance)
        
        # Update used tasks list
        if task_name not in comp_entry["used_in_tasks"]:
            comp_entry["used_in_tasks"].append(task_name)
        
        # Update last updated time
        comp_entry["last_updated"] = component_info.get("timestamp", "")
        
        # Update task records
        if "tasks" not in self.components:
            self.components["tasks"] = {}
        
        if task_name not in self.components["tasks"]:
            self.components["tasks"][task_name] = {
                "components_used": [],
                "best_performance": 0.0,
                "last_updated": component_info.get("timestamp", "")
            }
        
        if component_name not in self.components["tasks"][task_name]["components_used"]:
            self.components["tasks"][task_name]["components_used"].append(component_name)
        
        # Update statistics
        self.components["statistics"]["total_components"] = len(self.components["components"])
        self.components["statistics"]["total_tasks"] = len(self.components["tasks"])
        self.components["statistics"]["update_count"] += 1
        
        self.save_database()
    
    def get_relevant_components(self, task_description: str, top_k: int = 5) -> List[Tuple[str, Dict]]:
        """
        Get relevant components (simplified version: return all components)
        
        Args:
            task_description: Task description
            top_k: Return top K components
            
        Returns:
            List of components (component name, component information)
        """
        if "components" not in self.components:
            return []
        
        # Sort by average importance score
        scored_components = []
        for comp_name, comp_info in self.components["components"].items():
            if comp_info["importance_scores"]:
                avg_score = np.mean(comp_info["importance_scores"])
                scored_components.append((comp_name, comp_info, avg_score))
        
        # Sort by score
        scored_components.sort(key=lambda x: x[2], reverse=True)
        
        # Return top K
        return [(name, info) for name, info, _ in scored_components[:top_k]]
    
    def get_component_summary(self) -> str:
        """Get component database summary"""
        if "components" not in self.components:
            return "Component database is empty"
        
        summary = f"Component Database Summary:\n"
        summary += f"- Total components: {self.components['statistics'].get('total_components', 0)}\n"
        summary += f"- Total tasks: {self.components['statistics'].get('total_tasks', 0)}\n"
        summary += f"- Update count: {self.components['statistics'].get('update_count', 0)}\n"
        
        # Top 5 most important components
        relevant = self.get_relevant_components("", top_k=5)
        if relevant:
            summary += "\nTop 5 important components:\n"
            for i, (comp_name, comp_info) in enumerate(relevant, 1):
                avg_importance = np.mean(comp_info.get("importance_scores", [0.5]))
                task_count = len(comp_info.get("used_in_tasks", []))
                summary += f"  {i}. {comp_name}: Average importance {avg_importance:.2f}, used in {task_count} tasks\n"
        
        return summary


# Utility function
def analyze_reward_function_iteration(iter_num: int, best_code_path: str, 
                                     tensorboard_logs: Dict, task_name: str) -> Dict[str, Any]:
    """
    Analyze reward function for a single iteration
    
    Args:
        iter_num: Iteration number
        best_code_path: Path to the best reward function code file
        tensorboard_logs: Tensorboard logs
        task_name: Task name
        
    Returns:
        Analysis result
    """
    analyzer = RewardComponentAnalyzer()
    
    try:
        # Read code
        with open(best_code_path, 'r') as f:
            code = f.read()
        
        # Extract components
        components = analyzer.extract_components_from_code(code)
        
        if not components:
            logger.warning(f"Iteration {iter_num}: No reward components found")
            return {"success": False, "message": "No reward components found"}
        
        # Analyze importance
        importance_scores = analyzer.analyze_component_importance(
            tensorboard_logs, list(components.keys())
        )
        
        # Extract code snippets
        code_snippets = analyzer.extract_component_code_snippets(code, list(components.keys()))
        
        # Prepare result
        result = {
            "success": True,
            "iteration": iter_num,
            "task": task_name,
            "components_found": len(components),
            "component_details": []
        }
        
        for comp_name in components.keys():
            result["component_details"].append({
                "name": comp_name,
                "importance_score": importance_scores.get(comp_name, 0.5),
                "code_preview": components[comp_name],
                "full_snippet": code_snippets.get(comp_name, ""),
                "timestamp": f"iter_{iter_num}"
            })
        
        logger.info(f"Iteration {iter_num}: Analysis completed, found {len(components)} components")
        return result
        
    except Exception as e:
        logger.error(f"Error analyzing iteration {iter_num}: {e}")
        return {"success": False, "error": str(e)}


if __name__ == "__main__":
    # Test code
    logging.basicConfig(level=logging.INFO)
    
    # Test component extraction
    test_code = """
@torch.jit.script
def compute_reward(self):
    # Calculate distance reward
    distance = torch.norm(self.object_pos - self.target_pos, dim=-1)
    distance_reward = torch.exp(-distance * 5.0)
    
    # Calculate alignment reward
    alignment = torch.sum(self.object_rot * self.target_rot, dim=-1)
    alignment_reward = alignment * 2.0
    
    # Calculate speed penalty
    speed = torch.norm(self.object_linvel, dim=-1)
    speed_penalty = -torch.clamp(speed - 1.0, min=0.0) * 0.5
    
    rew_dict = {
        "distance_reward": distance_reward,
        "alignment_reward": alignment_reward,
        "speed_penalty": speed_penalty
    }
    
    total_reward = distance_reward + alignment_reward + speed_penalty
    return total_reward, rew_dict
"""
    
    analyzer = RewardComponentAnalyzer()
    components = analyzer.extract_components_from_code(test_code)
    print("Extracted components:", components)
    
    # Test database
    db = ComponentDatabase("test_db.json")
    print("\nDatabase summary:")
    print(db.get_component_summary())
