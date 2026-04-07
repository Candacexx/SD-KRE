"""
环境适配器 - 为不同环境提供统一的属性访问接口
解决Eureka中属性不存在的问题，保持框架通用性
注意：延迟导入torch以避免与Isaac Gym的导入顺序冲突
"""

import re
from typing import Dict, Tuple, List, Any, Optional

# 注意：torch将在需要时延迟导入，以避免与Isaac Gym的导入顺序冲突


class EnvAdapter:
    """环境适配器，为不同环境提供统一接口"""
    
    # 环境特定的属性映射
    # 格式: '属性名': ('源属性', (起始索引, 结束索引))
    ENV_ATTRIBUTE_MAPS = {
        'ant': {
            'vel_loc': ('obs_buf', (1, 4)),      # 从obs_buf提取局部速度
            'up_proj': ('obs_buf', (10, 11)),    # 从obs_buf提取向上投影
            'heading_proj': ('obs_buf', (11, 12)), # 从obs_buf提取朝向投影
            'velocity': ('root_states', (7, 10)), # 从root_states提取速度
            'ang_velocity': ('root_states', (10, 13)), # 从root_states提取角速度
            'torso_position': ('root_states', (0, 3)), # 从root_states提取躯干位置
        },
        'humanoid': {
            'body_vel': ('obs_buf', (13, 16)),     # 人体环境身体速度
            'body_ang_vel': ('obs_buf', (16, 19)), # 人体环境身体角速度
            'dof_pos': ('obs_buf', (23, 45)),      # 关节位置
            'dof_vel': ('obs_buf', (45, 67)),      # 关节速度
        },
        'cartpole': {
            'cart_position': ('obs_buf', (0, 1)),  # 小车位置
            'pole_angle': ('obs_buf', (1, 2)),     # 杆角度
            'cart_velocity': ('obs_buf', (2, 3)),  # 小车速度
            'pole_angular_velocity': ('obs_buf', (3, 4)), # 杆角速度
        },
        'anymal': {
            'base_lin_vel': ('obs_buf', (0, 3)),   # 基座线性速度
            'base_ang_vel': ('obs_buf', (3, 6)),   # 基座角速度
            'projected_gravity': ('obs_buf', (6, 9)), # 投影重力
        }
    }
    
    # 所有环境都有的通用属性
    COMMON_ATTRIBUTES = [
        'root_states', 'obs_buf', 'potentials', 'prev_potentials',
        'dt', 'dof_pos', 'dof_vel', 'actions', 'rew_buf'
    ]
    
    def __init__(self, env_instance, env_name: str):
        """
        初始化环境适配器
        
        Args:
            env_instance: 环境实例
            env_name: 环境名称，如 'ant', 'humanoid', 'cartpole'
        """
        self.env = env_instance
        self.env_name = env_name.lower()
        self.attribute_map = self.ENV_ATTRIBUTE_MAPS.get(self.env_name, {})
        
        # 缓存已解析的属性
        self._cached_attributes = {}
        
    def get_attribute(self, attr_name: str) -> Any:
        """
        获取属性，如果不存在则尝试从映射中提取
        
        Args:
            attr_name: 属性名称
            
        Returns:
            属性值
            
        Raises:
            AttributeError: 属性不存在且无法从映射中提取
        """
        # 延迟导入torch以避免与Isaac Gym的导入顺序冲突
        import torch
        
        # 检查缓存
        if attr_name in self._cached_attributes:
            return self._cached_attributes[attr_name]
        
        # 1. 首先尝试直接获取属性
        if hasattr(self.env, attr_name):
            value = getattr(self.env, attr_name)
            self._cached_attributes[attr_name] = value
            return value
        
        # 2. 尝试从属性映射中提取
        if attr_name in self.attribute_map:
            source_attr, indices = self.attribute_map[attr_name]
            
            if hasattr(self.env, source_attr):
                source = getattr(self.env, source_attr)
                
                if isinstance(indices, tuple) and len(indices) == 2:
                    # 从张量中切片提取
                    start_idx, end_idx = indices
                    if isinstance(source, torch.Tensor):
                        value = source[:, start_idx:end_idx]
                        self._cached_attributes[attr_name] = value
                        return value
        
        # 3. 尝试通用提取模式
        value = self._try_general_extraction(attr_name)
        if value is not None:
            self._cached_attributes[attr_name] = value
            return value
        
        raise AttributeError(
            f"Attribute '{attr_name}' not available in {self.env_name} environment. "
            f"Available attributes: {list(self.get_all_attributes().keys())}"
        )
    
    def _try_general_extraction(self, attr_name: str) -> Optional[Any]:
        """尝试通用提取模式"""
        # 模式1: 从obs_buf中提取，属性名包含索引，如 'obs_0_3'
        if attr_name.startswith('obs_'):
            parts = attr_name.split('_')
            if len(parts) == 3 and hasattr(self.env, 'obs_buf'):
                try:
                    start_idx = int(parts[1])
                    end_idx = int(parts[2])
                    return self.env.obs_buf[:, start_idx:end_idx]
                except (ValueError, IndexError):
                    pass
        
        # 模式2: 从root_states中提取，如 'root_0_3'
        if attr_name.startswith('root_'):
            parts = attr_name.split('_')
            if len(parts) == 3 and hasattr(self.env, 'root_states'):
                try:
                    start_idx = int(parts[1])
                    end_idx = int(parts[2])
                    return self.env.root_states[:, start_idx:end_idx]
                except (ValueError, IndexError):
                    pass
        
        return None
    
    def get_all_attributes(self) -> Dict[str, Any]:
        """获取所有可用属性的字典"""
        attributes = {}
        
        # 1. 添加直接可用的属性
        for attr in dir(self.env):
            if not attr.startswith('_') and not callable(getattr(self.env, attr)):
                try:
                    attributes[attr] = getattr(self.env, attr)
                except:
                    pass
        
        # 2. 添加通过映射可用的属性（但不实际获取值，避免递归）
        for attr_name in self.attribute_map:
            if attr_name not in attributes:
                # 只标记映射存在，不实际调用get_attribute
                attributes[attr_name] = f"MAPPED_FROM_{self.attribute_map[attr_name][0]}"
        
        return attributes
    
    def get_available_attributes_description(self) -> str:
        """生成环境可用属性的描述，用于LLM提示"""
        # 延迟导入torch以避免与Isaac Gym的导入顺序冲突
        import torch
        
        description = "## Available Environment Attributes\n\n"
        
        # 直接可用的属性
        direct_attrs = []
        for attr in dir(self.env):
            if not attr.startswith('_') and not callable(getattr(self.env, attr)):
                # 跳过一些内部属性
                if attr not in ['cfg', 'sim', 'gym', 'device', 'viewer']:
                    direct_attrs.append(attr)
        
        if direct_attrs:
            description += "### Direct Attributes (accessible via self.attribute_name)\n"
            # 分组显示：张量、标量、其他
            tensor_attrs = []
            scalar_attrs = []
            other_attrs = []
            
            for attr in sorted(direct_attrs)[:20]:  # 限制数量
                try:
                    value = getattr(self.env, attr)
                    if isinstance(value, torch.Tensor):
                        tensor_attrs.append(f"- {attr}: Tensor{list(value.shape)}")
                    elif isinstance(value, (int, float)):
                        scalar_attrs.append(f"- {attr}: {type(value).__name__}")
                    else:
                        other_attrs.append(f"- {attr}: {type(value).__name__}")
                except:
                    other_attrs.append(f"- {attr}: unknown")
            
            if tensor_attrs:
                description += "\n**Tensors:**\n" + "\n".join(tensor_attrs) + "\n"
            if scalar_attrs:
                description += "\n**Scalars:**\n" + "\n".join(scalar_attrs) + "\n"
            if other_attrs:
                description += "\n**Others:**\n" + "\n".join(other_attrs) + "\n"
        
        # 通过映射可用的属性
        if self.attribute_map:
            description += "\n### Mapped Attributes (extracted from observation buffer)\n"
            for attr, (source, indices) in self.attribute_map.items():
                if isinstance(indices, tuple) and len(indices) == 2:
                    description += f"- {attr}: {source}[{indices[0]}:{indices[1]}]\n"
                else:
                    description += f"- {attr}: {source}\n"
        
        # 通用建议
        description += "\n### Usage Tips\n"
        description += "1. Always use attributes that are listed above\n"
        description += "2. For tensors extracted from obs_buf, use the mapped attribute names\n"
        description += "3. If you need a specific observation component not listed, "
        description += "you can request it in the format 'obs_start_end' (e.g., 'obs_1_4' for obs_buf[:, 1:4])\n"
        
        return description
    
    def validate_reward_signature(self, reward_signature: str) -> Tuple[bool, List[str]]:
        """
        验证奖励函数签名是否使用有效属性
        
        Args:
            reward_signature: 奖励函数签名，如 "compute_reward(self.vel_loc, self.up_proj)"
            
        Returns:
            (是否有效, 无效属性列表)
        """
        # 提取所有 self.xxx 的参数
        pattern = r'self\.(\w+)'
        params = re.findall(pattern, reward_signature)
        
        invalid_params = []
        for param in params:
            try:
                # 尝试获取属性，如果失败则标记为无效
                self.get_attribute(param)
            except AttributeError:
                invalid_params.append(param)
        
        return len(invalid_params) == 0, invalid_params
    
    def fix_reward_signature(self, code_string: str, invalid_params: List[str]) -> str:
        """
        修复奖励函数签名，将无效参数替换为有效替代
        
        Args:
            code_string: 原始代码字符串
            invalid_params: 无效参数列表
            
        Returns:
            修复后的代码字符串
        """
        if not invalid_params:
            return code_string
        
        # 建立修复映射
        fix_mapping = {}
        for param in invalid_params:
            if param in self.attribute_map:
                source_attr, indices = self.attribute_map[param]
                if isinstance(indices, tuple):
                    fix_mapping[param] = f"{source_attr}[:, {indices[0]}:{indices[1]}]"
            elif param == 'velocity' and hasattr(self.env, 'root_states'):
                fix_mapping[param] = 'root_states[:, 7:10]'
            elif param == 'ang_velocity' and hasattr(self.env, 'root_states'):
                fix_mapping[param] = 'root_states[:, 10:13]'
        
        # 应用修复
        for old_param, new_expr in fix_mapping.items():
            # 替换函数调用中的参数
            code_string = code_string.replace(f'self.{old_param}', new_expr)
            
            # 更新函数签名中的参数类型
            # 查找参数定义并更新
            # 注意：这里我们匹配 'torch.Tensor' 但不实际导入torch
            param_pattern = rf'({old_param})\s*:\s*torch\.Tensor'
            if re.search(param_pattern, code_string):
                # 确定新参数名
                if 'obs_buf' in new_expr:
                    new_param = 'obs_buf'
                elif 'root_states' in new_expr:
                    new_param = 'root_states'
                else:
                    new_param = old_param + '_fixed'
                
                # 替换参数定义
                code_string = re.sub(
                    param_pattern,
                    f'{new_param}: torch.Tensor',
                    code_string
                )
        
        return code_string


def create_env_adapter(env_instance, env_name: str) -> EnvAdapter:
    """创建环境适配器的工厂函数"""
    return EnvAdapter(env_instance, env_name)
