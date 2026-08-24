import pytest
import pandas as pd
import os
import sys

# 把项目根目录加到路径
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE_DIR)

from dashboard.DataManager import DataManager


@pytest.mark.data
@pytest.mark.high
class TestDataLoader:
    """数据加载测试类"""

    @pytest.fixture(scope="class")
    def data_manager(self):
        """创建DataManager实例"""
        return DataManager()

    def test_data_manager_singleton(self, data_manager):
        """测试用例1：验证DataManager是单例模式"""
        dm2 = DataManager()
        assert data_manager is dm2, "DataManager 应该是单例模式"

    def test_data_not_empty(self, data_manager):
        """测试用例2：验证数据加载后不为空"""
        df = data_manager.get_data()
        assert df is not None, "数据不应该为 None"
        assert len(df) > 0, "数据条数应该大于 0"

    def test_data_has_columns(self, data_manager):
        """测试用例3：验证数据包含必要的列"""
        df = data_manager.get_data()
        # 改成你实际的列名
        expected_columns = ['per_price', 'AREA', 'district', 'roomnum', 'hall']
        for col in expected_columns:
            assert col in df.columns, f"数据缺少列：{col}"

    def test_data_row_count_reasonable(self, data_manager):
        """测试用例4：数据条数在合理范围"""
        df = data_manager.get_data()
        assert len(df) > 100, f"数据条数太少：{len(df)}"
        assert len(df) < 100000, f"数据条数太多：{len(df)}"
