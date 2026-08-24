import pytest
import sys
import os

# ========== 路径配置 ==========
# 把项目根目录加到Python路径里，这样才能导入项目里的模块
# 比如：from DataManager import DataManager

# 获取项目根目录（tests的上一级）
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)


# ========== Fixture（夹具）==========
# fixture 可以理解为"测试前的准备工作"或"公共的测试数据"
# 测试函数里直接写参数名就能用，不用自己创建

@pytest.fixture(scope="session")
def base_url():
    """
    基础URL fixture
    scope="session" 表示整个测试会话只创建一次
    """
    return "http://localhost:8000"


@pytest.fixture(scope="session")
def data_manager():
    """
    数据管理器单例 fixture
    整个测试过程只用一个实例
    """
    # 导入你的 DataManager（根据你项目实际的导入路径调整）
    # 比如你的 DataManager 在 dashboard/DataManager.py
    # 就写成：from dashboard.DataManager import DataManager
    from dashboard import DataManager  # 这里改成你实际的路径
    return DataManager()


@pytest.fixture(scope="function")
def sample_data():
    """
    示例测试数据 fixture
    scope="function" 表示每个测试函数都会重新创建
    这样测试之间不会互相影响
    """
    import pandas as pd
    data = {
        'price': [5.5, 6.2, 7.1, 8.3, 9.0, 8.8],
        'area': [45, 60, 75, 90, 110, 65],
        'region': ['南山', '福田', '罗湖', '宝安', '龙岗', '南山'],
        'month': ['2024-01', '2024-02', '2024-03', '2024-04', '2024-05', '2024-06']
    }
    return pd.DataFrame(data)
