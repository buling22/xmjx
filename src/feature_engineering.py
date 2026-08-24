# src/feature_engineering.py
"""
特征工程模块
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
import warnings
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression

from .config import *
from .utils import timer, data_logger

warnings.filterwarnings('ignore')


class FeatureEngineer:
    """特征工程师类"""

    def __init__(self, df: pd.DataFrame):
        """
        初始化特征工程师

        Args:
            df: 要处理的DataFrame
        """
        self.df = df.copy()
        self.original_shape = df.shape
        self.target_col = ANALYSIS_PARAMS['target_column']
        self.feature_info = {
            'original_features': list(df.columns)  # 确保初始化时就包含这个键
        }
        self.scalers = {}
        self.encoders = {}

    @timer
    def create_all_features(self) -> pd.DataFrame:
        """
        执行所有特征工程步骤

        Returns:
            处理后的DataFrame
        """
        print("=" * 80)
        print("开始特征工程...")
        print(f"原始特征数: {len(self.df.columns)}")

        # 执行特征工程步骤
        self.create_basic_features()
        self.create_interaction_features()
        self.create_polynomial_features()
        self.create_statistical_features()
        self.create_binary_features()

        # 转换和编码
        self.encode_categorical_features()
        self.apply_transformations()

        # 特征缩放
        self.scale_features()

        # 特征选择（可选）
        # self.select_features()

        # 最终处理缺失值
        if self.df.isnull().any().any():
            print("处理最终特征中的缺失值...")
            self.df = self.df.fillna(self.df.mean())

        print(f"\n特征工程完成!")
        print(f"新特征数: {len(self.df.columns)}")
        print(f"新增特征: {len(self.df.columns) - len(self.feature_info['original_features'])}")
        print("=" * 80)

        # 记录操作
        data_logger.log(
            "feature_engineering",
            f"创建了 {len(self.df.columns)} 个特征"
        )

        return self.df

    def create_basic_features(self):
        """创建基本特征"""
        print("\n1. 创建基本特征")

        # 对数变换
        if self.target_col in self.df.columns and (self.df[self.target_col] > 0).all():
            self.df[f'{self.target_col}_log'] = np.log(self.df[self.target_col])
            print(f"  创建: {self.target_col}_log")

        # 面积对数变换
        if 'AREA' in self.df.columns and (self.df['AREA'] > 0).all():
            self.df['AREA_log'] = np.log(self.df['AREA'])
            self.df['AREA_sqrt'] = np.sqrt(self.df['AREA'])
            print(f"  创建: AREA_log, AREA_sqrt")

        # 房间和厅的组合特征
        if all(col in self.df.columns for col in ['roomnum', 'hall']):
            self.df['total_rooms'] = self.df['roomnum'] + self.df['hall']
            self.df['room_hall_ratio'] = self.df['roomnum'] / (self.df['hall'] + 1)  # 加1避免除零
            print(f"  创建: total_rooms, room_hall_ratio")

        # 价格面积比
        if all(col in self.df.columns for col in [self.target_col, 'AREA']):
            self.df['price_per_sqm'] = self.df[self.target_col]  # 已经是单价
            if 'total_rooms' in self.df.columns:
                self.df['price_per_room'] = self.df[self.target_col] * self.df['AREA'] / (self.df['total_rooms'] + 1)
                print(f"  创建: price_per_room")

    def create_binary_features(self):
        """创建二值特征"""
        print("\n2. 创建二值特征")

        # 厅数是否为3
        if 'hall' in self.df.columns:
            self.df['hall_is_3'] = (self.df['hall'] == 3).astype(int)
            print(f"  创建: hall_is_3")

        # 是否是3房2厅（常见户型）
        if all(col in self.df.columns for col in ['roomnum', 'hall']):
            self.df['is_3room_2hall'] = ((self.df['roomnum'] == 3) & (self.df['hall'] == 2)).astype(int)
            print(f"  创建: is_3room_2hall")

        # 面积是否大于平均值
        if 'AREA' in self.df.columns:
            area_mean = self.df['AREA'].mean()
            self.df['area_above_avg'] = (self.df['AREA'] > area_mean).astype(int)
            print(f"  创建: area_above_avg")

        # 是否是高端区域
        if 'district' in self.df.columns:
            premium_districts = ['南山', '福田']
            self.df['is_premium_district'] = self.df['district'].isin(premium_districts).astype(int)
            print(f"  创建: is_premium_district")

    def create_interaction_features(self):
        """创建交互特征"""
        print("\n3. 创建交互特征")

        # 学区与地铁的交互
        if all(col in self.df.columns for col in ['school', 'subway']):
            self.df['school_x_subway'] = self.df['school'] * self.df['subway']
            print(f"  创建: school_x_subway")

        # 学区与高端区域的交互
        if all(col in self.df.columns for col in ['school', 'is_premium_district']):
            self.df['school_x_premium'] = self.df['school'] * self.df['is_premium_district']
            print(f"  创建: school_x_premium")

        # 面积与房间数的交互
        if all(col in self.df.columns for col in ['AREA', 'roomnum']):
            self.df['area_x_rooms'] = self.df['AREA'] * self.df['roomnum']
            self.df['area_per_room'] = self.df['AREA'] / (self.df['roomnum'] + 1)
            print(f"  创建: area_x_rooms, area_per_room")

    def create_polynomial_features(self):
        """创建多项式特征"""
        print("\n4. 创建多项式特征")

        # 面积的多项式特征
        if 'AREA' in self.df.columns:
            self.df['AREA_sq'] = self.df['AREA'] ** 2
            self.df['AREA_cube'] = self.df['AREA'] ** 3
            print(f"  创建: AREA_sq, AREA_cube")

        # 房间数的多项式特征
        if 'roomnum' in self.df.columns:
            self.df['roomnum_sq'] = self.df['roomnum'] ** 2
            print(f"  创建: roomnum_sq")

    def create_statistical_features(self):
        """创建统计特征（按区域）"""
        print("\n5. 创建统计特征")

        if 'district' not in self.df.columns:
            return

        # 按区域计算统计量
        district_stats = self.df.groupby('district').agg({
            self.target_col: ['mean', 'std', 'median'],
            'AREA': ['mean', 'std'] if 'AREA' in self.df.columns else []
        })

        # 扁平化列名
        district_stats.columns = [f'district_{col[0]}_{col[1]}' for col in district_stats.columns]
        district_stats = district_stats.reset_index()

        # 合并回原数据
        self.df = pd.merge(self.df, district_stats, on='district', how='left')

        # 创建相对特征
        if f'district_{self.target_col}_mean' in self.df.columns:
            self.df[f'{self.target_col}_vs_district_mean'] = (
                    self.df[self.target_col] / self.df[f'district_{self.target_col}_mean']
            )
            print(f"  创建: {self.target_col}_vs_district_mean")

        print(f"  创建了 {len(district_stats.columns) - 1} 个区域统计特征")

    def encode_categorical_features(self):
        """编码分类特征"""
        print("\n6. 编码分类特征")

        # 对区域进行独热编码
        if 'district' in self.df.columns:
            district_dummies = pd.get_dummies(self.df['district'], prefix='district')

            # 删除一列以避免共线性（以第一个区域为基准）
            if len(district_dummies.columns) > 1:
                district_dummies = district_dummies.iloc[:, 1:]

            # 合并到原数据
            self.df = pd.concat([self.df, district_dummies], axis=1)

            # 删除原始列
            self.df = self.df.drop(columns=['district'])

            print(f"  创建了 {len(district_dummies.columns)} 个区域哑变量")

        # 对楼层进行独热编码
        if 'C_floor' in self.df.columns:
            floor_dummies = pd.get_dummies(self.df['C_floor'], prefix='floor')

            # 删除一列（以'middle'为基准）
            if 'floor_middle' in floor_dummies.columns:
                floor_dummies = floor_dummies.drop(columns=['floor_middle'])

            # 合并到原数据
            self.df = pd.concat([self.df, floor_dummies], axis=1)

            # 删除原始列
            self.df = self.df.drop(columns=['C_floor'])

            print(f"  创建了 {len(floor_dummies.columns)} 个楼层哑变量")

        # 对房间数进行频数编码（如果类别较多）
        if 'roomnum' in self.df.columns and self.df['roomnum'].nunique() > 5:
            room_freq = self.df['roomnum'].value_counts(normalize=True)
            self.df['roomnum_freq_encoded'] = self.df['roomnum'].map(room_freq)
            print(f"  创建: roomnum_freq_encoded")

    def apply_transformations(self):
        """应用变换"""
        print("\n7. 应用数据变换")

        # 对高度偏斜的特征进行Box-Cox变换
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()

        # 移除目标变量
        if self.target_col in numeric_cols:
            numeric_cols.remove(self.target_col)
        if f'{self.target_col}_log' in numeric_cols:
            numeric_cols.remove(f'{self.target_col}_log')

        for col in numeric_cols:
            # 检查偏度
            skewness = self.df[col].skew()
            if abs(skewness) > 1:  # 高度偏斜
                # 确保所有值为正
                if (self.df[col] > 0).all():
                    from scipy import stats
                    try:
                        transformed, _ = stats.boxcox(self.df[col] + 1)  # 加1处理0值
                        self.df[f'{col}_boxcox'] = transformed
                        print(f"  对 {col} 应用Box-Cox变换 (偏度: {skewness:.2f})")
                    except:
                        pass

    def scale_features(self, method: str = 'standard'):
        """特征缩放"""
        print("\n8. 特征缩放")

        # 选择要缩放的特征（排除目标变量和ID类特征）
        features_to_scale = []
        for col in self.df.columns:
            # 排除目标变量、对数变换后的目标变量、二值特征、哑变量
            if (col not in [self.target_col, f'{self.target_col}_log'] and
                    self.df[col].dtype in [np.int64, np.float64] and
                    not col.startswith(('district_', 'floor_', 'is_', '_is_')) and
                    not col.endswith(('_is_', '_encoded'))):
                features_to_scale.append(col)

        if not features_to_scale:
            return

        if method == 'standard':
            scaler = StandardScaler()
            scaler_name = 'StandardScaler'
        elif method == 'minmax':
            scaler = MinMaxScaler()
            scaler_name = 'MinMaxScaler'
        else:
            return

        # 保存原始值（用于逆变换）
        original_values = self.df[features_to_scale].copy()

        # 应用缩放
        self.df[features_to_scale] = scaler.fit_transform(self.df[features_to_scale])

        # 保存缩放器
        self.scalers[method] = scaler

        print(f"  使用{scaler_name}缩放 {len(features_to_scale)} 个特征")

    def select_features(self, n_features: int = 20):
        """特征选择"""
        print(f"\n9. 特征选择 (选择前{n_features}个特征)")

        # 分离特征和目标变量
        X = self.df.drop(columns=[self.target_col, f'{self.target_col}_log'], errors='ignore')
        y = self.df[self.target_col]

        # 只选择数值型特征
        numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
        X_numeric = X[numeric_features]

        # 使用互信息进行特征选择
        selector = SelectKBest(score_func=mutual_info_regression, k=min(n_features, len(numeric_features)))
        selector.fit(X_numeric, y)

        # 获取选择的特征
        selected_mask = selector.get_support()
        selected_features = X_numeric.columns[selected_mask].tolist()

        # 保留选择的特征
        features_to_keep = selected_features + [
            col for col in self.df.columns
            if col not in numeric_features and col != self.target_col
        ]

        if self.target_col in self.df.columns:
            features_to_keep.append(self.target_col)

        self.df = self.df[features_to_keep]

        print(f"  从 {len(numeric_features)} 个数值特征中选择了 {len(selected_features)} 个")
        print(f"  最终特征数: {len(self.df.columns)}")

    def get_feature_importance(self, method: str = 'correlation') -> pd.DataFrame:
        """
        获取特征重要性

        Args:
            method: 方法，可选 'correlation', 'mutual_info'

        Returns:
            特征重要性DataFrame
        """
        if self.target_col not in self.df.columns:
            return pd.DataFrame()

        # 排除目标变量
        feature_cols = [col for col in self.df.columns if col != self.target_col]

        if method == 'correlation':
            # 计算与目标变量的相关系数
            importance_scores = []
            for col in feature_cols:
                if self.df[col].dtype in [np.int64, np.float64]:
                    corr = self.df[col].corr(self.df[self.target_col])
                    importance_scores.append(abs(corr))
                else:
                    importance_scores.append(0)

        elif method == 'mutual_info':
            # 计算互信息
            from sklearn.feature_selection import mutual_info_regression

            # 只计算数值型特征
            numeric_cols = [col for col in feature_cols if self.df[col].dtype in [np.int64, np.float64]]
            X_numeric = self.df[numeric_cols].fillna(0)
            y = self.df[self.target_col]

            mi_scores = mutual_info_regression(X_numeric, y)

            # 创建完整的分数列表
            importance_scores = []
            mi_dict = dict(zip(numeric_cols, mi_scores))
            for col in feature_cols:
                if col in mi_dict:
                    importance_scores.append(mi_dict[col])
                else:
                    importance_scores.append(0)

        else:
            return pd.DataFrame()

        # 创建重要性DataFrame
        importance_df = pd.DataFrame({
            'feature': feature_cols,
            'importance': importance_scores,
            'dtype': [str(self.df[col].dtype) for col in feature_cols]
        })

        importance_df = importance_df.sort_values('importance', ascending=False).reset_index(drop=True)

        return importance_df

    def get_feature_info(self) -> Dict:
        """获取特征信息"""
        return self.feature_info


# 方便的函数接口
def engineer_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """
    快速执行特征工程的函数接口

    Args:
        df: 输入数据

    Returns:
        (特征工程后的数据, 特征信息)
    """
    engineer = FeatureEngineer(df)
    engineered_df = engineer.create_all_features()
    return engineered_df, engineer.get_feature_info()