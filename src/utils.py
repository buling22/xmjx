# src/utils.py
"""
工具函数模块
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import math
from datetime import datetime
import json
import pickle
import hashlib
from typing import Dict, List, Tuple, Union, Any, Optional

from .config import *

warnings.filterwarnings('ignore')


def setup_visualization():
    """设置可视化参数"""
    import matplotlib
    matplotlib.use('Agg')  # 使用Agg后端，避免GUI相关的问题
    import matplotlib.pyplot as plt
    plt.style.use(VISUALIZATION_PARAMS['style'])
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['figure.figsize'] = VISUALIZATION_PARAMS['figure_size']
    plt.rcParams['figure.dpi'] = VISUALIZATION_PARAMS['dpi']


def timer(func):
    """计时装饰器"""
    from functools import wraps
    import time

    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        print(f"函数 {func.__name__} 执行时间: {end_time - start_time:.2f} 秒")
        return result

    return wrapper


def memory_usage(df: pd.DataFrame) -> str:
    """计算DataFrame的内存使用情况"""
    memory_mb = df.memory_usage(deep=True).sum() / 1024 ** 2
    return f"{memory_mb:.2f} MB"


def check_data_quality(df: pd.DataFrame) -> Dict:
    """检查数据质量"""
    quality_report = {
        'total_rows': int(len(df)),  # 转换为int
        'total_columns': int(len(df.columns)),  # 转换为int
        'duplicates': int(df.duplicated().sum()),  # 转换为int
        'missing_values': int(df.isnull().sum().sum()),  # 转换为int
        'missing_percentage': float((df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100),  # 转换为float
        'data_types': df.dtypes.astype(str).to_dict(),
        'memory_usage': float(df.memory_usage(deep=True).sum() / 1024 ** 2)  # 转换为float
    }

    # 数值型变量的统计
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        desc = df[numeric_cols].describe().T
        # 确保所有数值都是Python原生类型
        quality_report['numeric_stats'] = desc.astype(float).round(4).to_dict()

    return quality_report


def save_report(report: Dict, filename: str):
    """保存报告为JSON文件"""
    report_path = OUTPUT_PATHS['reports'] / filename
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"报告已保存至: {report_path}")


def load_report(filename: str) -> Dict:
    """加载JSON报告"""
    report_path = OUTPUT_PATHS['reports'] / filename
    with open(report_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_model(model: Any, filename: str):
    """保存模型"""
    model_path = OUTPUT_PATHS['models'] / filename
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"模型已保存至: {model_path}")


def load_model(filename: str) -> Any:
    """加载模型"""
    model_path = OUTPUT_PATHS['models'] / filename
    with open(model_path, 'rb') as f:
        return pickle.load(f)


def get_data_hash(df: pd.DataFrame) -> str:
    """获取数据的哈希值，用于缓存"""
    data_str = pd.util.hash_pandas_object(df).values.tobytes()
    return hashlib.md5(data_str).hexdigest()


def create_summary_table(df: pd.DataFrame, group_col: str, target_col: str) -> pd.DataFrame:
    """创建分组汇总表"""
    summary = df.groupby(group_col)[target_col].agg([
        ('count', 'count'),
        ('mean', 'mean'),
        ('median', 'median'),
        ('std', 'std'),
        ('min', 'min'),
        ('max', 'max'),
        ('q25', lambda x: x.quantile(0.25)),
        ('q75', lambda x: x.quantile(0.75))
    ]).round(4)

    summary['cv'] = (summary['std'] / summary['mean']).round(4)  # 变异系数
    return summary


def format_currency(value: float, currency: str = '¥') -> str:
    """格式化货币显示"""
    if value >= 10000:
        return f"{currency}{value / 10000:.2f}万"
    else:
        return f"{currency}{value:.2f}"


def calculate_price_per_sqm(total_price: float, area: float) -> float:
    """计算每平方米单价"""
    return total_price / area if area > 0 else 0


class DataLogger:
    """数据操作日志记录器"""

    def __init__(self):
        self.logs = []

    def log(self, operation: str, details: str):
        """记录操作日志"""
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'operation': operation,
            'details': details
        }
        self.logs.append(log_entry)
        print(f"[{log_entry['timestamp']}] {operation}: {details}")

    def save_logs(self, filename: str = 'data_operations_log.json'):
        """保存日志到文件"""
        log_path = OUTPUT_PATHS['reports'] / filename
        with open(log_path, 'w', encoding='utf-8') as f:
            json.dump(self.logs, f, ensure_ascii=False, indent=2)
        print(f"操作日志已保存至: {log_path}")


# 初始化数据日志记录器
data_logger = DataLogger()