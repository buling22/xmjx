# src/data_cleaner.py
"""
数据清洗模块 - 负责数据清洗和预处理
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union

import re
from .config import *
from .utils import timer, data_logger, check_data_quality


class DataCleaner:
    """数据清洗器类"""

    def __init__(self, df: pd.DataFrame):
        """
        初始化数据清洗器

        Args:
            df: 要清洗的DataFrame
        """
        self.df = df.copy()
        self.original_shape = df.shape
        self.cleaning_report = {}

    @timer
    def clean_all(self) -> pd.DataFrame:
        """
        执行所有清洗步骤

        Returns:
            清洗后的DataFrame
        """
        print("=" * 80)
        print("开始数据清洗...")
        print(f"原始数据形状: {self.original_shape}")

        # 记录清洗前的数据质量
        self.cleaning_report['before'] = check_data_quality(self.df)

        # 执行清洗步骤
        self.standardize_column_names()
        self.remove_duplicates()
        self.handle_missing_values()
        self.fix_data_types()
        self.handle_outliers()
        self.standardize_categorical_values()

        # 记录清洗后的数据质量
        self.cleaning_report['after'] = check_data_quality(self.df)

        # 生成清洗报告
        self._generate_cleaning_report()
        self.save_clean_data()



        data_logger.log(
            "clean_data",
            f"清洗完成: {self.original_shape[0]} -> {len(self.df)} 行, "
            f"{self.original_shape[1]} -> {len(self.df.columns)} 列"
        )

        print(f"数据清洗完成!")
        print(f"最终数据形状: {self.df.shape}")
        print("=" * 80)

        return self.df
    def save_clean_data(self):
        """保存清洗后的纯数据（用于展示，不含特征工程列）"""
        save_path = DATA_PATHS['processed'] / 'cleaned_data.csv'
        self.df.to_csv(save_path, index=False, encoding='utf-8-sig')
        print(f"✅ 清洗后的数据已保存到: {save_path}")
        print(f"   数据形状: {self.df.shape}")
    def standardize_column_names(self):
        """标准化列名"""
        print("标准化列名...")

        # 去除列名中的空格和特殊字符
        self.df.columns = [col.strip().replace(' ', '_').lower() for col in self.df.columns]

        # 应用列名映射
        rename_dict = {}
        for col in self.df.columns:
            # 查找对应的标准列名
            for std_col, possible_names in COLUMN_MAPPING.items():
                if col in [std_col.lower(), possible_names.lower()]:
                    rename_dict[col] = std_col
                    break

        if rename_dict:
            self.df = self.df.rename(columns=rename_dict)
            print(f"重命名列: {rename_dict}")

    def remove_duplicates(self):
        """删除重复值"""
        before = len(self.df)
        self.df = self.df.drop_duplicates()
        after = len(self.df)

        removed = before - after
        if removed > 0:
            print(f"删除 {removed} 个重复记录")

    def handle_missing_values(self, strategy: str = 'drop'):
        """
        处理缺失值

        Args:
            strategy: 处理策略，可选 'drop', 'mean', 'median', 'mode', 'ffill'
        """
        print("处理缺失值...")

        missing_before = self.df.isnull().sum().sum()

        if strategy == 'drop':
            # 只删除全为NaN的行
            self.df = self.df.dropna(how='all')

            # 对于关键列有缺失的行，考虑删除或填充
            key_columns = ['per_price', 'AREA']
            for col in key_columns:
                if col in self.df.columns:
                    missing_count = self.df[col].isnull().sum()
                    if missing_count > 0:
                        print(f"  删除 {missing_count} 个 {col} 缺失的记录")
                        self.df = self.df.dropna(subset=[col])

        elif strategy in ['mean', 'median', 'mode']:
            # 对数值列进行填充
            numeric_cols = self.df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                if self.df[col].isnull().any():
                    if strategy == 'mean':
                        fill_value = self.df[col].mean()
                    elif strategy == 'median':
                        fill_value = self.df[col].median()
                    else:  # mode
                        fill_value = self.df[col].mode()[0] if not self.df[col].mode().empty else 0

                    self.df[col] = self.df[col].fillna(fill_value)
                    print(f"  用{strategy}({fill_value:.2f})填充 {col}")

        elif strategy == 'ffill':
            self.df = self.df.fillna(method='ffill')

        missing_after = self.df.isnull().sum().sum()
        print(f"  缺失值处理完成: {missing_before} -> {missing_after}")

    def fix_data_types(self):
        """修正数据类型"""
        print("修正数据类型...")

        # 确保分类变量为字符串类型
        categorical_cols = ['district', 'C_floor']
        for col in categorical_cols:
            if col in self.df.columns:
                self.df[col] = self.df[col].astype(str)
                print(f"  {col}: 转换为字符串类型")

        # 确保二分类变量为整数类型
        binary_cols = ['school', 'subway']
        for col in binary_cols:
            if col in self.df.columns:
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce').fillna(0).astype(int)
                print(f"  {col}: 转换为整数类型")

        # 确保数值变量为浮点类型
        numeric_cols = ['per_price', 'AREA', 'roomnum', 'hall']
        for col in numeric_cols:
            if col in self.df.columns:
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
                print(f"  {col}: 转换为数值类型")

    def handle_outliers(self, method: str = 'iqr', threshold: float = 3.0):
        """
        处理异常值

        Args:
            method: 方法，可选 'iqr', 'zscore'
            threshold: 阈值
        """
        print("处理异常值...")

        if 'per_price' not in self.df.columns:
            return

        before = len(self.df)

        if method == 'iqr':
            # IQR方法
            Q1 = self.df['per_price'].quantile(0.25)
            Q3 = self.df['per_price'].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR

            outliers_mask = (self.df['per_price'] < lower_bound) | (self.df['per_price'] > upper_bound)

        elif method == 'zscore':
            # Z-score方法
            z_scores = np.abs((self.df['per_price'] - self.df['per_price'].mean()) /
                              self.df['per_price'].std())
            outliers_mask = z_scores > threshold

        else:
            return

        outliers_count = outliers_mask.sum()
        if outliers_count > 0:
            print(f"  发现 {outliers_count} 个异常值")

            # 可以选择删除或缩尾处理
            # 这里选择缩尾处理
            if method == 'iqr':
                self.df.loc[self.df['per_price'] < lower_bound, 'per_price'] = lower_bound
                self.df.loc[self.df['per_price'] > upper_bound, 'per_price'] = upper_bound
                print(f"  使用缩尾处理: [{lower_bound:.2f}, {upper_bound:.2f}]")

        after = len(self.df)
        removed = before - after
        if removed > 0:
            print(f"  删除 {removed} 个异常值记录")

    def standardize_categorical_values(self):
        """标准化分类变量的取值"""
        print("标准化分类变量...")

        # 标准化区域名称
        if 'district' in self.df.columns:
            # 应用区域映射
            def map_district(x):
                x = str(x).strip()
                for chinese, pinyin in DISTRICT_MAPPING.items():
                    if chinese in x or pinyin in x.lower():
                        return chinese
                return x

            self.df['district'] = self.df['district'].apply(map_district)
            print(f"  标准化区域名称: {self.df['district'].unique()}")

        # 标准化楼层分类
        if 'C_floor' in self.df.columns:
            # 将楼层分类标准化为 low, middle, high
            def standardize_floor(x):
                x = str(x).lower().strip()
                if '低' in x or 'low' in x:
                    return 'low'
                elif '中' in x or 'middle' in x:
                    return 'middle'
                elif '高' in x or 'high' in x:
                    return 'high'
                else:
                    return 'middle'  # 默认值

            self.df['C_floor'] = self.df['C_floor'].apply(standardize_floor)
            print(f"  标准化楼层: {self.df['C_floor'].unique()}")

        # 确保房间数和厅数为整数
        for col in ['roomnum', 'hall']:
            if col in self.df.columns:
                self.df[col] = self.df[col].apply(lambda x: int(float(x)) if pd.notnull(x) else x)
                print(f"  {col}: 确保为整数类型")

    def _generate_cleaning_report(self):
        """生成清洗报告"""
        report = {
            'original_shape': self.original_shape,
            'cleaned_shape': self.df.shape,
            'rows_removed': self.original_shape[0] - len(self.df),
            'columns_removed': self.original_shape[1] - len(self.df.columns),
            'quality_before': self.cleaning_report['before'],
            'quality_after': self.cleaning_report['after'],
            'timestamp': pd.Timestamp.now().isoformat()
        }

        # 将numpy类型转换为Python原生类型，以便JSON序列化
        def convert_numpy_types(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {key: convert_numpy_types(value) for key, value in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_numpy_types(item) for item in obj]
            return obj

        report = convert_numpy_types(report)

        self.cleaning_report['summary'] = report

        # 保存报告
        from .utils import save_report
        save_report(report, 'data_cleaning_report.json')

    def get_cleaning_report(self) -> Dict:
        """获取清洗报告"""
        return self.cleaning_report


# 方便的函数接口
def clean_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """
    快速清洗数据的函数接口

    Args:
        df: 原始DataFrame

    Returns:
        (清洗后的DataFrame, 清洗报告)
    """
    cleaner = DataCleaner(df)
    cleaned_df = cleaner.clean_all()
    return cleaned_df, cleaner.get_cleaning_report()
