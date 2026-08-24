import pandas as pd
import numpy as np
import os


class DataManager:
    """单例模式的数据管理器"""

    _instance = None
    _dataset = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._data_load()
        return cls._instance

    @classmethod
    def _data_load(cls):
        """加载CSV数据，优先用清洗后的纯数据"""
        try:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

            # 优先读清洗后的纯数据
            clean_path = os.path.join(base_dir, 'data', 'processed', 'cleaned_data.csv')
            final_path = os.path.join(base_dir, 'data', 'processed', 'final_processed_data.csv')

            if os.path.exists(clean_path):
                file_path = clean_path
                print(f"✅ 使用清洗后的数据: cleaned_data.csv")
                cls._dataset = pd.read_csv(file_path, encoding='utf-8-sig')
            else:
                file_path = final_path
                print(f"⚠️ 未找到 cleaned_data.csv，使用 final_processed_data.csv")
                cls._dataset = pd.read_csv(file_path, encoding='utf-8-sig')

                # 只保留展示需要的列
                display_columns = ['district', 'roomnum', 'hall', 'AREA', 'C_floor',
                                   'floor_num', 'school', 'subway', 'per_price']
                existing_columns = [col for col in display_columns if col in cls._dataset.columns]
                cls._dataset = cls._dataset[existing_columns]

            print(f"✅ 数据加载成功，共 {len(cls._dataset)} 行")

            # 简单预处理
            cls._dataset = cls._dataset.dropna()

            numeric_cols = ['roomnum', 'hall', 'AREA', 'floor_num', 'school', 'subway', 'per_price']
            for col in numeric_cols:
                if col in cls._dataset.columns:
                    cls._dataset[col] = pd.to_numeric(cls._dataset[col], errors='coerce')

            print(f"✅ 数据预处理完成，剩余 {len(cls._dataset)} 行")

        except FileNotFoundError:
            print(f"❌ 数据文件不存在")
            cls._dataset = None
        except Exception as e:
            print(f"❌ 数据加载失败: {e}")
            cls._dataset = None

    # ========== 下面这些方法和 _data_load 同级，是类的方法 ==========

    def get_data(self):
        """获取完整数据集"""
        return self._dataset

    def get_avg_price(self):
        """获取平均单价"""
        if self._dataset is not None and 'per_price' in self._dataset.columns:
            return round(self._dataset['per_price'].mean(), 2)
        return None

    def get_avg_area(self):
        """获取平均面积"""
        if self._dataset is not None and 'AREA' in self._dataset.columns:
            return round(self._dataset['AREA'].mean(), 1)
        return None

    def get_total_count(self):
        """获取总房源数"""
        if self._dataset is not None:
            return len(self._dataset)
        return 0

    def get_district_count(self):
        """获取覆盖区域数"""
        if self._dataset is not None and 'district' in self._dataset.columns:
            return self._dataset['district'].nunique()
        return None

    def get_district_avg_price(self):
        """按区域获取平均房价"""
        if self._dataset is not None and 'district' in self._dataset.columns:
            result = self._dataset.groupby('district')['per_price'].mean().round(2)
            return result.to_dict()
        return None


# ========== 这个函数在类外面，没有缩进 ==========

def get_data_manager():
    """获取DataManager单例"""
    return DataManager()