# src/eda.py
"""
探索性数据分析模块 - 负责数据的探索性分析
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Union
import warnings

from .config import *
from .utils import timer, data_logger, setup_visualization

warnings.filterwarnings('ignore')
setup_visualization()


class EDAnalyzer:
    """探索性数据分析器"""

    def __init__(self, df: pd.DataFrame):
        """
        初始化探索性数据分析器

        Args:
            df: 输入数据
        """
        self.df = df.copy()
        self.target_col = ANALYSIS_PARAMS['target_column']
        self.analysis_results = {}

    @timer
    def comprehensive_analysis(self) -> Dict:
        """
        执行全面的探索性数据分析

        Returns:
            分析结果字典
        """
        print("=" * 80)
        print("开始探索性数据分析 (EDA)")
        print("=" * 80)

        # 基础统计分析
        print("\n1. 基础统计分析")
        self.basic_statistics()

        # 数据质量分析
        print("\n2. 数据质量分析")
        self.data_quality_analysis()

        # 目标变量分析
        print("\n3. 目标变量分析")
        self.target_variable_analysis()

        # 特征分析
        print("\n4. 特征分析")
        self.feature_analysis()

        # 相关性分析
        print("\n5. 相关性分析")
        self.correlation_analysis()

        data_logger.log(
            "eda",
            f"完成了全面的探索性数据分析，数据形状: {self.df.shape}"
        )

        print("\n探索性数据分析完成!")
        print("=" * 80)

        return self.analysis_results

    def basic_statistics(self):
        """基础统计分析"""
        print("  执行基础统计分析...")

        # 数据基本信息
        basic_info = {
            'shape': self.df.shape,
            'columns': list(self.df.columns),
            'dtypes': self.df.dtypes.astype(str).to_dict(),
            'memory_usage': self.df.memory_usage(deep=True).sum() / 1024**2
        }

        # 描述性统计
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            desc_stats = self.df[numeric_cols].describe()
            basic_info['descriptive_stats'] = desc_stats.round(4).to_dict()

        self.analysis_results['basic_info'] = basic_info

        print(f"    数据形状: {basic_info['shape']}")
        print(f"    内存使用: {basic_info['memory_usage']:.2f} MB")
        print(f"    数值型特征数: {len(numeric_cols)}")

    def data_quality_analysis(self):
        """数据质量分析"""
        print("  执行数据质量分析...")

        quality_report = {
            'total_rows': len(self.df),
            'total_columns': len(self.df.columns),
            'duplicates': self.df.duplicated().sum(),
            'missing_values': self.df.isnull().sum().sum(),
            'missing_percentage': (self.df.isnull().sum().sum() /
                                 (len(self.df) * len(self.df.columns))) * 100
        }

        # 各列缺失值情况
        missing_by_column = self.df.isnull().sum()
        missing_by_column = missing_by_column[missing_by_column > 0].sort_values(ascending=False)
        quality_report['missing_by_column'] = missing_by_column.to_dict()

        # 数据类型分布
        dtype_counts = self.df.dtypes.value_counts()
        quality_report['dtype_distribution'] = dtype_counts.astype(str).to_dict()

        self.analysis_results['data_quality'] = quality_report

        print(f"    重复行数: {quality_report['duplicates']}")
        print(f"    缺失值总数: {quality_report['missing_values']}")
        print(f"    缺失值比例: {quality_report['missing_percentage']:.2f}%")

    def target_variable_analysis(self):
        """目标变量分析"""
        print("  执行目标变量分析...")

        if self.target_col not in self.df.columns:
            print(f"    未找到目标变量 '{self.target_col}'")
            return

        target_data = self.df[self.target_col]

        target_analysis = {
            'mean': target_data.mean(),
            'median': target_data.median(),
            'std': target_data.std(),
            'min': target_data.min(),
            'max': target_data.max(),
            'skewness': target_data.skew(),
            'kurtosis': target_data.kurtosis()
        }

        # 分位数
        quantiles = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
        target_analysis['quantiles'] = target_data.quantile(quantiles).to_dict()

        self.analysis_results['target_analysis'] = target_analysis

        print(f"    均值: {target_analysis['mean']:.4f}")
        print(f"    中位数: {target_analysis['median']:.4f}")
        print(f"    标准差: {target_analysis['std']:.4f}")
        print(f"    偏度: {target_analysis['skewness']:.4f}")
        print(f"    峰度: {target_analysis['kurtosis']:.4f}")

    def feature_analysis(self):
        """特征分析"""
        print("  执行特征分析...")

        feature_info = {
            'numeric_features': [],
            'categorical_features': [],
            'binary_features': []
        }

        # 分类特征和数值特征
        for col in self.df.columns:
            if col == self.target_col:
                continue

            if self.df[col].dtype in ['object', 'category']:
                feature_info['categorical_features'].append(col)
            else:
                unique_values = self.df[col].nunique()
                if unique_values == 2:
                    feature_info['binary_features'].append(col)
                else:
                    feature_info['numeric_features'].append(col)

        # 数值特征统计
        if feature_info['numeric_features']:
            numeric_stats = {}
            for col in feature_info['numeric_features']:
                numeric_stats[col] = {
                    'mean': self.df[col].mean(),
                    'std': self.df[col].std(),
                    'min': self.df[col].min(),
                    'max': self.df[col].max(),
                    'missing': self.df[col].isnull().sum()
                }
            feature_info['numeric_stats'] = numeric_stats

        # 分类特征统计
        if feature_info['categorical_features']:
            categorical_stats = {}
            for col in feature_info['categorical_features']:
                value_counts = self.df[col].value_counts()
                categorical_stats[col] = {
                    'unique_values': len(value_counts),
                    'top_values': value_counts.head(5).to_dict(),
                    'missing': self.df[col].isnull().sum()
                }
            feature_info['categorical_stats'] = categorical_stats

        self.analysis_results['feature_info'] = feature_info

        print(f"    数值特征数: {len(feature_info['numeric_features'])}")
        print(f"    分类特征数: {len(feature_info['categorical_features'])}")
        print(f"    二元特征数: {len(feature_info['binary_features'])}")

    def correlation_analysis(self):
        """相关性分析"""
        print("  执行相关性分析...")

        # 选择数值型列
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()

        if len(numeric_cols) <= 1:
            print("    数值型特征不足，跳过相关性分析")
            return

        # 计算相关性矩阵
        corr_matrix = self.df[numeric_cols].corr().round(4)

        correlation_results = {
            'correlation_matrix': corr_matrix.to_dict(),
            'high_correlations': []
        }

        # 找出高相关性的特征对（排除自相关）
        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_value = corr_matrix.iloc[i, j]
                if abs(corr_value) > 0.7:  # 高相关性阈值
                    high_corr_pairs.append({
                        'feature1': corr_matrix.columns[i],
                        'feature2': corr_matrix.columns[j],
                        'correlation': corr_value
                    })

        correlation_results['high_correlations'] = high_corr_pairs
        self.analysis_results['correlation_analysis'] = correlation_results

        # 与目标变量的相关性
        if self.target_col in corr_matrix.columns:
            target_corr = corr_matrix[self.target_col].drop(self.target_col).sort_values(key=abs, ascending=False)
            correlation_results['target_correlations'] = target_corr.to_dict()

            print(f"    与目标变量最相关的前5个特征:")
            for i, (feature, corr) in enumerate(target_corr.head().items()):
                print(f"      {i+1}. {feature}: {corr:.4f}")

        print(f"    发现 {len(high_corr_pairs)} 对高相关特征")


# 方便的函数接口
def perform_eda(df: pd.DataFrame) -> Dict:
    """
    快速执行探索性数据分析的函数接口

    Args:
        df: 输入数据

    Returns:
        分析结果字典
    """
    analyzer = EDAnalyzer(df)
    return analyzer.comprehensive_analysis()
