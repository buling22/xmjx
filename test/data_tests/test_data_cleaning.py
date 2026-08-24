import pytest
import pandas as pd
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE_DIR)

from dashboard.DataManager import DataManager


@pytest.mark.data
@pytest.mark.high
class TestDataCleaning:
    """数据清洗测试类"""

    @pytest.fixture(scope="class")
    def df(self):
        """获取加载并清洗后的数据"""
        dm = DataManager()
        return dm.get_data()

    def test_no_null_per_price(self, df):
        """测试用例：单价列没有空值"""
        null_count = df['per_price'].isnull().sum()
        assert null_count == 0, f"单价列有 {null_count} 个空值"

    def test_no_null_area(self, df):
        """测试用例：面积列没有空值"""
        null_count = df['AREA'].isnull().sum()
        assert null_count == 0, f"面积列有 {null_count} 个空值"

    def test_per_price_positive(self, df):
        """测试用例：所有单价都是正数"""
        negative_count = (df['per_price'] <= 0).sum()
        assert negative_count == 0, f"有 {negative_count} 条单价 <= 0"

    def test_per_price_reasonable(self, df):
        """测试用例：单价在合理范围（1-30万/㎡）"""
        too_low = (df['per_price'] < 1).sum()
        too_high = (df['per_price'] > 30).sum()
        assert too_low == 0, f"有 {too_low} 条单价 < 1万/㎡"
        assert too_high == 0, f"有 {too_high} 条单价 > 30万/㎡"

    def test_area_positive(self, df):
        """测试用例：所有面积都是正数"""
        negative_count = (df['AREA'] <= 0).sum()
        assert negative_count == 0, f"有 {negative_count} 条面积 <= 0"

    def test_area_reasonable(self, df):
        """测试用例：面积在合理范围（10-1000㎡）"""
        too_small = (df['AREA'] < 10).sum()
        too_large = (df['AREA'] > 1000).sum()
        assert too_small == 0, f"有 {too_small} 条面积 < 10㎡"
        assert too_large == 0, f"有 {too_large} 条面积 > 1000㎡"

    def test_no_duplicates(self, df):
        """测试用例：没有完全重复的数据行"""
        dup_count = df.duplicated().sum()
        assert dup_count == 0, f"有 {dup_count} 条重复数据"

    def test_roomnum_reasonable(self, df):
        """测试用例：卧室数在合理范围（1-10）"""
        too_small = (df['roomnum'] < 1).sum()
        too_large = (df['roomnum'] > 10).sum()
        assert too_small == 0, f"有 {too_small} 条卧室数 < 1"
        assert too_large == 0, f"有 {too_large} 条卧室数 > 10"

    def test_district_count(self, df):
        """测试用例：覆盖10个区域"""
        district_count = df['district'].nunique()
        assert district_count == 10, f"应该覆盖10个区域，实际是 {district_count} 个"

    def test_school_binary(self, df):
        """测试用例：school字段只能是0或1"""
        invalid = df[~df['school'].isin([0, 1])]
        assert len(invalid) == 0, f"有 {len(invalid)} 条school字段不是0或1"

    def test_subway_binary(self, df):
        """测试用例：subway字段只能是0或1"""
        invalid = df[~df['subway'].isin([0, 1])]
        assert len(invalid) == 0, f"有 {len(invalid)} 条subway字段不是0或1"
