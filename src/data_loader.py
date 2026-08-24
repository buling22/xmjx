# src/data_loader.py
"""
数据加载模块 - 负责加载和合并原始数据
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import warnings

from .config import *
from .utils import timer, data_logger

warnings.filterwarnings('ignore')


class DataLoader:
    """数据加载器类"""

    def __init__(self, data_path: Optional[Path] = None):
        """
        初始化数据加载器

        Args:
            data_path: 数据路径，如果为None则使用配置文件中的路径
        """
        self.data_path = data_path or DATA_PATHS['raw']
        self.df = None
        self.loaded_files = []

    @timer
    def load_all_files(self, file_pattern: str = DATA_FILE_PATTERN) -> pd.DataFrame:
        """
        加载所有数据文件

        Args:
            file_pattern: 文件模式，用于匹配要加载的文件

        Returns:
            合并后的DataFrame
        """
        print("=" * 80)
        print("开始加载数据文件...")
        print(f"数据路径: {self.data_path}")

        # 获取所有匹配的文件
        all_files = list(self.data_path.glob(file_pattern))
        print(f"找到 {len(all_files)} 个数据文件")

        if not all_files:
            raise FileNotFoundError(f"在 {self.data_path} 中未找到匹配 {file_pattern} 的文件")

        # 逐个加载文件
        data_frames = []
        for file_path in all_files:
            try:
                df = self._load_single_file(file_path)
                data_frames.append(df)
                self.loaded_files.append(str(file_path.name))
                print(f"✓ 已加载: {file_path.name} ({len(df)} 行)")
            except Exception as e:
                print(f"✗ 加载失败 {file_path.name}: {e}")

        if not data_frames:
            raise ValueError("没有成功加载任何数据文件")

        # 合并所有数据
        self.df = pd.concat(data_frames, ignore_index=True, sort=False)

        # 记录操作
        data_logger.log(
            "load_data",
            f"从 {len(all_files)} 个文件加载了 {len(self.df)} 条记录"
        )

        print(f"\n数据加载完成!")
        print(f"总记录数: {len(self.df)}")
        print(f"总列数: {len(self.df.columns)}")
        print(f"已加载文件: {', '.join(self.loaded_files)}")
        print("=" * 80)

        return self.df

    def _load_single_file(self, file_path: Path) -> pd.DataFrame:
        """
        加载单个数据文件

        Args:
            file_path: 文件路径

        Returns:
            加载的DataFrame
        """
        # 根据文件扩展名选择加载方法
        if file_path.suffix.lower() in ['.xls', '.xlsx']:
            df = pd.read_excel(file_path)
        elif file_path.suffix.lower() == '.csv':
            df = pd.read_csv(file_path, encoding='utf-8')
        else:
            raise ValueError(f"不支持的文件格式: {file_path.suffix}")

        # 从文件名提取区域信息（如果可能）
        region_name = self._extract_region_from_filename(file_path.name)
        if region_name and 'district' not in df.columns:
            df['district'] = region_name

        return df

    def _extract_region_from_filename(self, filename: str) -> Optional[str]:
        """
        从文件名提取区域信息

        Args:
            filename: 文件名

        Returns:
            区域名称或None
        """
        # 示例：从 "szfj_nanshan.xls" 提取 "南山"
        filename_lower = filename.lower()

        for chinese_name, pinyin_name in DISTRICT_MAPPING.items():
            if pinyin_name in filename_lower:
                return chinese_name

        return None

    def get_data_info(self) -> Dict:
        """
        获取数据信息

        Returns:
            包含数据信息的字典
        """
        if self.df is None:
            return {}

        info = {
            'shape': self.df.shape,
            'columns': list(self.df.columns),
            'dtypes': self.df.dtypes.astype(str).to_dict(),
            'loaded_files': self.loaded_files,
            'memory_usage': self.df.memory_usage(deep=True).sum() / 1024 ** 2,
            'sample_data': self.df.head(3).to_dict('records')
        }

        return info

    def save_processed_data(self, filename: str = 'processed_data.csv'):
        """
        保存处理后的数据

        Args:
            filename: 保存的文件名
        """
        if self.df is None:
            print("没有数据可保存")
            return

        save_path = DATA_PATHS['processed'] / filename
        self.df.to_csv(save_path, index=False, encoding='utf-8-sig')

        data_logger.log(
            "save_data",
            f"保存处理后的数据到 {save_path}"
        )

        print(f"数据已保存至: {save_path}")

    def load_processed_data(self, filename: str = 'processed_data.csv') -> pd.DataFrame:
        """
        加载已处理的数据

        Args:
            filename: 文件名

        Returns:
            加载的DataFrame
        """
        load_path = DATA_PATHS['processed'] / filename

        if not load_path.exists():
            print(f"文件不存在: {load_path}")
            return None

        self.df = pd.read_csv(load_path, encoding='utf-8-sig')

        data_logger.log(
            "load_processed_data",
            f"从 {load_path} 加载了 {len(self.df)} 条记录"
        )

        print(f"已从 {load_path} 加载数据")
        return self.df


# 方便的函数接口
def load_data(file_pattern: str = DATA_FILE_PATTERN) -> pd.DataFrame:
    """
    快速加载数据的函数接口

    Args:
        file_pattern: 文件模式

    Returns:
        合并后的DataFrame
    """
    loader = DataLoader()
    return loader.load_all_files(file_pattern)


def get_sample_data(n_samples: int = 100, random_state: int = 42) -> pd.DataFrame:
    """
    获取样本数据（用于快速测试）

    Args:
        n_samples: 样本数量
        random_state: 随机种子

    Returns:
        样本DataFrame
    """
    loader = DataLoader()
    if loader.df is None:
        loader.load_all_files()

    return loader.df.sample(n=min(n_samples, len(loader.df)),
                            random_state=random_state)

