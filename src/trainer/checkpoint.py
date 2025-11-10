"""
该模块负责训练状态的持久化，包括加载和保存检查点。
"""
import torch
import os
from typing import Dict, Any

class CheckpointHandler:
    """
    负责序列化和反序列化检查点文件。
    
    职责：
    - 将包含训练状态的字典保存到文件。
    - 从文件加载状态字典。
    
    本类不关心状态字典的具体内容，也不负责将状态恢复到模型或优化器中。
    """
    
    @staticmethod
    def save(state: Dict[str, Any], filepath: str):
        """
        将状态字典保存到指定文件。
        
        Args:
            state (Dict[str, Any]): 要保存的状态字典。
            filepath (str): 保存检查点的完整文件路径。
        """
        save_dir = os.path.dirname(filepath)
        os.makedirs(save_dir, exist_ok=True)
        torch.save(state, filepath)
        # print(f"Checkpoint saved to {filepath}") # 在回调中打印，这里只负责保存

    @staticmethod
    def load(filepath: str) -> Dict[str, Any]:
        """
        从文件加载状态字典。
        
        Args:
            filepath (str): 检查点文件的完整路径。
            
        Returns:
            Dict[str, Any]: 从文件加载的状态字典。
            
        Raises:
            FileNotFoundError: 如果检查点文件不存在。
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Checkpoint file not found at {filepath}")

        state = torch.load(filepath, map_location='cpu')
        return state

    @staticmethod
    def extract_model_state_dict(state: Dict[str, Any]):
        """
        从状态字典中提取 model_state_dict（兼容旧格式）。
        如果状态字典包含 'model_state_dict' 键则返回之；否则如果字典不包含 'epoch' 等训练元信息，则假定整个字典就是模型权重。
        """
        if not isinstance(state, dict):
            return None
        if 'model_state_dict' in state:
            return state['model_state_dict']
        # 启发式判断：如果没有训练元信息（如 epoch/global_step），则可能整个字典就是 state_dict
        if 'epoch' not in state and 'trainer_state' not in state:
            return state
        return None
