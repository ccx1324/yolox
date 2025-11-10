import os
import sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
# Ensure the project root (not the src/ directory) is on sys.path so
# imports like `from src.utils.show import ...` resolve correctly.
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
print(f"Added {ROOT} to sys.path for test imports.")

import pytest
from src.utils.show import Visualizer
# 测试 Visualizer 类的基本功能
class TestVisualizer:

    # 测试1: 检查是否可以用一个简单的类名列表成功初始化
    def test_initialization_success(self):
        """
        测试 Visualizer 是否可以用有效的 class_names 列表成功初始化。
        """
        class_names = ["cat", "dog", "person"]
        visualizer = Visualizer(class_names)
        
        # 断言1: 检查类名是否被正确存储
        assert visualizer.class_names == class_names
        
        # 断言2: 检查类别的数量是否正确
        assert visualizer.num_classes == len(class_names)
        
        # 断言3: 检查是否为每个类都生成了颜色
        assert len(visualizer.colors) == len(class_names)

    # 测试2: 检查当传入无效参数时是否会按预期失败
    def test_initialization_failure_with_invalid_type(self):
        """
        测试当 class_names 不是列表或元组时，初始化是否会引发 TypeError。
        """
        # 使用 pytest.raises 来捕获预期的异常
        with pytest.raises(TypeError):
            # 传入一个字符串，这应该是无效的
            Visualizer("cat, dog, person")

    # 测试3: 检查空列表是否能被正确处理
    def test_initialization_with_empty_list(self):
        """
        测试当传入一个空列表时，Visualizer 是否能正常工作。
        """
        class_names = []
        visualizer = Visualizer(class_names)
        
        assert visualizer.class_names == []
        assert visualizer.num_classes == 0
        assert len(visualizer.colors) == 0

# 你也可以在类外部编写独立的测试函数
def test_color_generation():
    """
    测试颜色生成逻辑是否为不同数量的类返回正确数量的颜色。
    """
    class_names = ["class1", "class2", "class3", "class4", "class5"]
    visualizer = Visualizer(class_names)
    assert len(visualizer.colors) == 5

