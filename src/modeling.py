# src/modeling.py
"""
建模模块 - 负责构建和评估预测模型
"""

# ====== 添加这9行代码 ======
import sys
import os
from pathlib import Path

# 获取当前文件路径
current_file = Path(__file__).resolve()
# 获取src目录
src_dir = current_file.parent
# 获取项目根目录
project_root = src_dir.parent

# 添加到Python路径
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(src_dir))
# ========================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Union, Any
import warnings
from datetime import datetime

from sklearn.model_selection import train_test_split, cross_val_score, KFold, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    explained_variance_score, mean_absolute_percentage_error
)
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.formula.api import ols
import joblib
import shap

from config import *
try:
    from utils import timer, data_logger, setup_visualization, save_model, load_model
except ImportError:
    # 导入失败时提供空实现
    def setup_visualization():
        pass
    
    def timer(func):
        """计时装饰器的空实现"""
        return func
        
    class DataLogger:
        def log(self, operation, details):
            pass
            
        def save_logs(self):
            pass
    
    data_logger = DataLogger()

warnings.filterwarnings('ignore')
setup_visualization()


class ModelBuilder:
    """模型构建器"""

    def __init__(self, df: pd.DataFrame):
        """
        初始化模型构建器

        Args:
            df: 输入数据
        """
        self.df = df.copy()
        self.target_col = ANALYSIS_PARAMS['target_column']
        self.log_target_col = ANALYSIS_PARAMS['log_target_column']
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None

    @timer
    def build_all_models(self, use_log_target: bool = True) -> Dict:
        """
        构建所有模型

        Args:
            use_log_target: 是否使用对数变换后的目标变量

        Returns:
            模型结果字典
        """
        print("=" * 80)
        print("开始构建预测模型")
        print("=" * 80)

        # 准备数据
        X_train, X_test, y_train, y_test = self.prepare_data(use_log_target)

        # 记录数据信息
        self.results['data_info'] = {
            'train_shape': X_train.shape,
            'test_shape': X_test.shape,
            'use_log_target': use_log_target,
            'features': list(X_train.columns)
        }

        # 构建基准模型
        print("\n1. 基准模型")
        self.build_baseline_model(X_train, X_test, y_train, y_test)

        # 构建线性模型
        print("\n2. 线性模型")
        self.build_linear_models(X_train, X_test, y_train, y_test)

        # 构建树模型
        print("\n3. 树模型")
        self.build_tree_models(X_train, X_test, y_train, y_test)

        # 构建其他模型
        print("\n4. 其他模型")
        self.build_other_models(X_train, X_test, y_train, y_test)

        # 模型比较
        print("\n5. 模型比较")
        self.compare_models()

        # 模型解释（如果可用）
        if self.best_model is not None:
            print("\n6. 模型解释")
            self.explain_model(self.best_model, X_train, X_test, y_train, y_test)

        # 保存最佳模型
        self.save_best_model()

        data_logger.log(
            "model_building",
            f"构建了 {len(self.models)} 个模型，最佳模型: {self.best_model_name}"
        )

        print("\n模型构建完成!")
        print("=" * 80)

        return self.results

    def prepare_data(self, use_log_target: bool = True) -> Tuple:
        """
        准备建模数据

        Args:
            use_log_target: 是否使用对数变换后的目标变量

        Returns:
            (X_train, X_test, y_train, y_test)
        """
        print("准备建模数据...")

        # 选择目标变量
        if use_log_target and self.log_target_col in self.df.columns:
            target = self.log_target_col
            print(f"使用目标变量: {target} (对数变换)")
        elif self.target_col in self.df.columns:
            target = self.target_col
            print(f"使用目标变量: {target} (原始)")
        else:
            raise ValueError("未找到目标变量")

        # 分离特征和目标
        X = self.df.drop(columns=[self.target_col, self.log_target_col], errors='ignore')
        y = self.df[target]

        # 移除可能的ID列和非数值列
        non_numeric_cols = X.select_dtypes(exclude=[np.number]).columns
        if len(non_numeric_cols) > 0:
            print(f"移除非数值列: {list(non_numeric_cols)}")
            X = X.drop(columns=non_numeric_cols)

        # 检查并处理缺失值
        if X.isnull().any().any():
            print("处理特征中的缺失值...")
            # 使用均值填充缺失值
            X = X.fillna(X.mean())

        if y.isnull().any():
            print("处理目标变量中的缺失值...")
            # 使用均值填充目标变量的缺失值
            y = y.fillna(y.mean())

        # 再次检查确保没有缺失值
        if X.isnull().any().any():
            print("警告: 仍有缺失值存在，将使用0填充")
            X = X.fillna(0)

        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=ANALYSIS_PARAMS['test_size'],
            random_state=ANALYSIS_PARAMS['random_state']
        )

        print(f"训练集: {X_train.shape}")
        print(f"测试集: {X_test.shape}")
        print(f"特征数: {X_train.shape[1]}")

        return X_train, X_test, y_train, y_test

    def build_baseline_model(self, X_train, X_test, y_train, y_test):
        """构建基准模型"""
        print("  构建基准模型...")

        # 使用平均值作为基准
        y_pred_baseline = np.full_like(y_test, y_train.mean())

        # 评估基准模型
        metrics = self.evaluate_model(y_test, y_pred_baseline, is_log=('log' in str(y_train.name)))

        self.results['baseline'] = {
            'model_name': 'Baseline (Mean)',
            'metrics': metrics,
            'predictions': y_pred_baseline.tolist()[:10]  # 保存前10个预测值用于示例
        }

        print(f"    基准模型 R²: {metrics['r2']:.4f}")
        print(f"    基准模型 RMSE: {metrics['rmse']:.4f}")

    def build_linear_models(self, X_train, X_test, y_train, y_test):
        """构建线性模型"""
        print("  构建线性回归模型...")

        # 1. 普通线性回归
        lr_model = LinearRegression(**MODEL_PARAMS['linear'])
        lr_model.fit(X_train, y_train)
        y_pred_lr = lr_model.predict(X_test)

        metrics_lr = self.evaluate_model(y_test, y_pred_lr, is_log=('log' in str(y_train.name)))

        self.models['linear_regression'] = lr_model
        self.results['linear_regression'] = {
            'model': lr_model,
            'metrics': metrics_lr,
            'coef': lr_model.coef_.tolist() if hasattr(lr_model, 'coef_') else None,
            'intercept': lr_model.intercept_ if hasattr(lr_model, 'intercept_') else None
        }

        print(f"    线性回归 R²: {metrics_lr['r2']:.4f}")

        # 2. 岭回归
        ridge_model = Ridge(**MODEL_PARAMS['ridge'])
        ridge_model.fit(X_train, y_train)
        y_pred_ridge = ridge_model.predict(X_test)

        metrics_ridge = self.evaluate_model(y_test, y_pred_ridge, is_log=('log' in str(y_train.name)))

        self.models['ridge'] = ridge_model
        self.results['ridge'] = {
            'model': ridge_model,
            'metrics': metrics_ridge
        }

        print(f"    岭回归 R²: {metrics_ridge['r2']:.4f}")

        # 3. Lasso回归
        lasso_model = Lasso(**MODEL_PARAMS['lasso'])
        lasso_model.fit(X_train, y_train)
        y_pred_lasso = lasso_model.predict(X_test)

        metrics_lasso = self.evaluate_model(y_test, y_pred_lasso, is_log=('log' in str(y_train.name)))

        self.models['lasso'] = lasso_model
        self.results['lasso'] = {
            'model': lasso_model,
            'metrics': metrics_lasso
        }

        print(f"    Lasso回归 R²: {metrics_lasso['r2']:.4f}")

        # 4. 统计模型（带p值）
        try:
            X_train_sm = sm.add_constant(X_train)
            X_test_sm = sm.add_constant(X_test)

            sm_model = sm.OLS(y_train, X_train_sm).fit()
            y_pred_sm = sm_model.predict(X_test_sm)

            metrics_sm = self.evaluate_model(y_test, y_pred_sm, is_log=('log' in str(y_train.name)))

            self.models['statsmodels_ols'] = sm_model
            self.results['statsmodels_ols'] = {
                'model': sm_model,
                'metrics': metrics_sm,
                'summary': str(sm_model.summary()),
                'pvalues': sm_model.pvalues.to_dict() if hasattr(sm_model, 'pvalues') else None
            }

            print(f"    统计模型 R²: {metrics_sm['r2']:.4f}")

            # 显示显著特征
            if hasattr(sm_model, 'pvalues'):
                significant_features = sm_model.pvalues[sm_model.pvalues < 0.05].index.tolist()
                print(f"    显著特征: {len(significant_features)}个")
        except Exception as e:
            print(f"    统计模型构建失败: {e}")

    def build_tree_models(self, X_train, X_test, y_train, y_test):
        """构建树模型"""
        print("  构建树模型...")

        # 1. 决策树
        dt_model = DecisionTreeRegressor(
            max_depth=10,
            random_state=ANALYSIS_PARAMS['random_state']
        )
        dt_model.fit(X_train, y_train)
        y_pred_dt = dt_model.predict(X_test)

        metrics_dt = self.evaluate_model(y_test, y_pred_dt, is_log=('log' in str(y_train.name)))

        self.models['decision_tree'] = dt_model
        self.results['decision_tree'] = {
            'model': dt_model,
            'metrics': metrics_dt,
            'feature_importance': dt_model.feature_importances_.tolist() if hasattr(dt_model,
                                                                                    'feature_importances_') else None
        }

        print(f"    决策树 R²: {metrics_dt['r2']:.4f}")

        # 2. 随机森林
        rf_model = RandomForestRegressor(**MODEL_PARAMS['random_forest'])
        rf_model.fit(X_train, y_train)
        y_pred_rf = rf_model.predict(X_test)

        metrics_rf = self.evaluate_model(y_test, y_pred_rf, is_log=('log' in str(y_train.name)))

        self.models['random_forest'] = rf_model
        self.results['random_forest'] = {
            'model': rf_model,
            'metrics': metrics_rf,
            'feature_importance': rf_model.feature_importances_.tolist() if hasattr(rf_model,
                                                                                    'feature_importances_') else None
        }

        print(f"    随机森林 R²: {metrics_rf['r2']:.4f}")

        # 3. 梯度提升树
        gb_model = GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=ANALYSIS_PARAMS['random_state']
        )
        gb_model.fit(X_train, y_train)
        y_pred_gb = gb_model.predict(X_test)

        metrics_gb = self.evaluate_model(y_test, y_pred_gb, is_log=('log' in str(y_train.name)))

        self.models['gradient_boosting'] = gb_model
        self.results['gradient_boosting'] = {
            'model': gb_model,
            'metrics': metrics_gb
        }

        print(f"    梯度提升树 R²: {metrics_gb['r2']:.4f}")

    def build_other_models(self, X_train, X_test, y_train, y_test):
        """构建其他模型"""
        print("  构建其他模型...")

        # 1. SVR（需要特征缩放）
        try:
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            svr_model = SVR(kernel='rbf', C=100, gamma=0.1, epsilon=0.1)
            svr_model.fit(X_train_scaled, y_train)
            y_pred_svr = svr_model.predict(X_test_scaled)

            metrics_svr = self.evaluate_model(y_test, y_pred_svr, is_log=('log' in str(y_train.name)))

            self.models['svr'] = svr_model
            self.results['svr'] = {
                'model': svr_model,
                'scaler': scaler,
                'metrics': metrics_svr
            }

            print(f"    SVR R²: {metrics_svr['r2']:.4f}")
        except Exception as e:
            print(f"    SVR构建失败: {e}")

        # 2. KNN
        try:
            knn_model = KNeighborsRegressor(n_neighbors=5)
            knn_model.fit(X_train, y_train)
            y_pred_knn = knn_model.predict(X_test)

            metrics_knn = self.evaluate_model(y_test, y_pred_knn, is_log=('log' in str(y_train.name)))

            self.models['knn'] = knn_model
            self.results['knn'] = {
                'model': knn_model,
                'metrics': metrics_knn
            }

            print(f"    KNN R²: {metrics_knn['r2']:.4f}")
        except Exception as e:
            print(f"    KNN构建失败: {e}")

    def evaluate_model(self, y_true, y_pred, is_log: bool = False) -> Dict:
        """
        评估模型性能

        Args:
            y_true: 真实值
            y_pred: 预测值
            is_log: 是否为对数尺度

        Returns:
            评估指标字典
        """
        # 如果是对数尺度，需要转换回原始尺度进行评估
        if is_log:
            y_true_orig = np.exp(y_true)
            y_pred_orig = np.exp(y_pred)
        else:
            y_true_orig = y_true
            y_pred_orig = y_pred

        metrics = {
            'mse': mean_squared_error(y_true_orig, y_pred_orig),
            'rmse': np.sqrt(mean_squared_error(y_true_orig, y_pred_orig)),
            'mae': mean_absolute_error(y_true_orig, y_pred_orig),
            'r2': r2_score(y_true_orig, y_pred_orig),
            'explained_variance': explained_variance_score(y_true_orig, y_pred_orig),
            'mape': mean_absolute_percentage_error(y_true_orig, y_pred_orig),
            'is_log_scale': is_log
        }

        # 添加对数尺度的评估（如果适用）
        if is_log:
            metrics['mse_log'] = mean_squared_error(y_true, y_pred)
            metrics['rmse_log'] = np.sqrt(mean_squared_error(y_true, y_pred))
            metrics['r2_log'] = r2_score(y_true, y_pred)

        return metrics

    def compare_models(self):
        """比较所有模型"""
        print("  比较模型性能...")

        comparison_data = []

        for model_name, result in self.results.items():
            if model_name == 'data_info':
                continue

            metrics = result['metrics']

            comparison_data.append({
                'Model': model_name.replace('_', ' ').title(),
                'R²': metrics['r2'],
                'RMSE': metrics['rmse'],
                'MAE': metrics['mae'],
                'MAPE': f"{metrics['mape'] * 100:.2f}%",
                'Explained Variance': metrics['explained_variance']
            })

        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('R²', ascending=False).reset_index(drop=True)

        # 保存比较结果
        self.results['model_comparison'] = comparison_df.to_dict('records')

        print("\n模型性能比较:")
        print(comparison_df.to_string(index=False))

        # 确定最佳模型（基于R²）
        best_model_row = comparison_df.iloc[0]
        self.best_model_name = best_model_row['Model'].lower().replace(' ', '_')

        if self.best_model_name in self.models:
            self.best_model = self.models[self.best_model_name]

        print(f"\n最佳模型: {best_model_row['Model']}")
        print(f"最佳模型 R²: {best_model_row['R²']:.4f}")
        print(f"最佳模型 RMSE: {best_model_row['RMSE']:.4f}")

        # 可视化模型比较
        self.plot_model_comparison(comparison_df)

    def plot_model_comparison(self, comparison_df: pd.DataFrame):
        """绘制模型比较图"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 1. R²比较
        axes[0, 0].barh(range(len(comparison_df)), comparison_df['R²'].values)
        axes[0, 0].set_yticks(range(len(comparison_df)))
        axes[0, 0].set_yticklabels(comparison_df['Model'].values)
        axes[0, 0].set_xlabel('R² Score')
        axes[0, 0].set_title('模型R²分数比较')
        axes[0, 0].invert_yaxis()

        # 添加数值标签
        for i, v in enumerate(comparison_df['R²'].values):
            axes[0, 0].text(v, i, f' {v:.3f}', va='center')

        # 2. RMSE比较
        axes[0, 1].barh(range(len(comparison_df)), comparison_df['RMSE'].values)
        axes[0, 1].set_yticks(range(len(comparison_df)))
        axes[0, 1].set_yticklabels(comparison_df['Model'].values)
        axes[0, 1].set_xlabel('RMSE')
        axes[0, 1].set_title('模型RMSE比较')
        axes[0, 1].invert_yaxis()

        for i, v in enumerate(comparison_df['RMSE'].values):
            axes[0, 1].text(v, i, f' {v:.2f}', va='center')

        # 3. MAE比较
        axes[1, 0].barh(range(len(comparison_df)), comparison_df['MAE'].values)
        axes[1, 0].set_yticks(range(len(comparison_df)))
        axes[1, 0].set_yticklabels(comparison_df['Model'].values)
        axes[1, 0].set_xlabel('MAE')
        axes[1, 0].set_title('模型MAE比较')
        axes[1, 0].invert_yaxis()

        for i, v in enumerate(comparison_df['MAE'].values):
            axes[1, 0].text(v, i, f' {v:.2f}', va='center')

        # 4. 散点图：R² vs RMSE
        axes[1, 1].scatter(comparison_df['R²'], comparison_df['RMSE'], s=100, alpha=0.6)
        for i, row in comparison_df.iterrows():
            axes[1, 1].annotate(row['Model'], (row['R²'], row['RMSE']),
                                fontsize=9, alpha=0.7)
        axes[1, 1].set_xlabel('R² Score')
        axes[1, 1].set_ylabel('RMSE')
        axes[1, 1].set_title('R² vs RMSE')
        axes[1, 1].grid(True, alpha=0.3)

        plt.suptitle('模型性能比较', fontsize=16)
        plt.tight_layout()

        save_path = OUTPUT_PATHS['figures'] / 'model_comparison.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()  # 关闭图形以释放内存

    def explain_model(self, model, X_train, X_test, y_train, y_test):
        """解释模型"""
        print("  解释最佳模型...")

        if model is None:
            print("    无最佳模型可解释")
            return

        try:
            # 获取特征重要性
            if hasattr(model, 'feature_importances_'):
                feature_importance = model.feature_importances_
                feature_names = X_train.columns

                # 创建特征重要性DataFrame
                importance_df = pd.DataFrame({
                    'feature': feature_names,
                    'importance': feature_importance
                })
                importance_df = importance_df.sort_values('importance', ascending=False)

                # 保存特征重要性
                self.results['feature_importance'] = importance_df.to_dict('records')

                # 可视化特征重要性
                self.plot_feature_importance(importance_df)

                print(f"    最重要的5个特征:")
                for i, row in importance_df.head(5).iterrows():
                    print(f"      {row['feature']}: {row['importance']:.4f}")

            # SHAP值解释（如果可用）
            if 'random_forest' in str(type(model)).lower() or 'gradient' in str(type(model)).lower():
                try:
                    import shap

                    # 计算SHAP值
                    explainer = shap.TreeExplainer(model)
                    shap_values = explainer.shap_values(X_test)

                    # 可视化SHAP摘要图
                    plt.figure(figsize=(10, 6))
                    shap.summary_plot(shap_values, X_test, show=False)
                    plt.title('SHAP特征重要性摘要')
                    plt.tight_layout()

                    save_path = OUTPUT_PATHS['figures'] / 'shap_summary.png'
                    plt.savefig(save_path, dpi=300, bbox_inches='tight')
                    plt.close()

                    print("    SHAP分析完成")
                except Exception as e:
                    print(f"    SHAP分析失败: {e}")

            # 残差分析
            if hasattr(model, 'predict'):
                y_pred = model.predict(X_test)

                # 如果是对数尺度，转换回原始尺度
                if 'log' in str(y_train.name):
                    y_test_orig = np.exp(y_test)
                    y_pred_orig = np.exp(y_pred)
                else:
                    y_test_orig = y_test
                    y_pred_orig = y_pred

                residuals = y_test_orig - y_pred_orig

                # 绘制残差图
                self.plot_residual_analysis(y_test_orig, y_pred_orig, residuals)

        except Exception as e:
            print(f"    模型解释失败: {e}")

    def plot_feature_importance(self, importance_df: pd.DataFrame, top_n: int = 15):
        """绘制特征重要性图"""
        # 取前top_n个特征
        top_features = importance_df.head(top_n)

        plt.figure(figsize=(10, 8))

        # 创建颜色渐变
        colors = plt.cm.viridis(np.linspace(0, 1, len(top_features)))

        bars = plt.barh(range(len(top_features)), top_features['importance'].values, color=colors)
        plt.yticks(range(len(top_features)), top_features['feature'].values)
        plt.xlabel('特征重要性')
        plt.title(f'Top {top_n} 特征重要性')
        plt.gca().invert_yaxis()

        # 添加数值标签
        for i, (bar, importance) in enumerate(zip(bars, top_features['importance'].values)):
            plt.text(importance, i, f' {importance:.4f}', va='center')

        plt.tight_layout()

        save_path = OUTPUT_PATHS['figures'] / 'feature_importance.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

    def plot_residual_analysis(self, y_true, y_pred, residuals):
        """绘制残差分析图"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 1. 残差 vs 预测值
        axes[0, 0].scatter(y_pred, residuals, alpha=0.5)
        axes[0, 0].axhline(y=0, color='r', linestyle='--')
        axes[0, 0].set_xlabel('预测值')
        axes[0, 0].set_ylabel('残差')
        axes[0, 0].set_title('残差 vs 预测值')
        axes[0, 0].grid(True, alpha=0.3)

        # 2. 残差分布
        axes[0, 1].hist(residuals, bins=50, edgecolor='black', alpha=0.7)
        axes[0, 1].set_xlabel('残差')
        axes[0, 1].set_ylabel('频数')
        axes[0, 1].set_title('残差分布')
        axes[0, 1].grid(True, alpha=0.3)

        # 添加正态分布曲线
        mu, sigma = residuals.mean(), residuals.std()
        x = np.linspace(residuals.min(), residuals.max(), 100)
        y = stats.norm.pdf(x, mu, sigma) * len(residuals) * (residuals.max() - residuals.min()) / 50
        axes[0, 1].plot(x, y, 'r-', linewidth=2)

        # 3. QQ图
        stats.probplot(residuals, dist="norm", plot=axes[1, 0])
        axes[1, 0].set_title('残差QQ图')
        axes[1, 0].grid(True, alpha=0.3)

        # 4. 实际值 vs 预测值
        axes[1, 1].scatter(y_true, y_pred, alpha=0.5)

        # 添加对角线
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        axes[1, 1].plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8)

        axes[1, 1].set_xlabel('实际值')
        axes[1, 1].set_ylabel('预测值')
        axes[1, 1].set_title('实际值 vs 预测值')
        axes[1, 1].grid(True, alpha=0.3)

        # 添加R²值
        r2 = r2_score(y_true, y_pred)
        axes[1, 1].text(0.05, 0.95, f'R² = {r2:.4f}',
                        transform=axes[1, 1].transAxes,
                        fontsize=12, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.suptitle('模型残差分析', fontsize=16)
        plt.tight_layout()

        save_path = OUTPUT_PATHS['figures'] / 'residual_analysis.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

    def save_best_model(self):
        """保存最佳模型"""
        if self.best_model is not None and self.best_model_name is not None:
            model_path = OUTPUT_PATHS['models'] / f'best_model_{self.best_model_name}.pkl'

            # 保存模型
            joblib.dump(self.best_model, model_path)

            print(f"\n最佳模型已保存至: {model_path}")

            # 保存模型信息
            model_info = {
                'model_name': self.best_model_name,
                'timestamp': datetime.now().isoformat(),
                'performance': self.results.get(self.best_model_name, {}).get('metrics', {}),
                'features': self.results['data_info']['features']
            }

            info_path = OUTPUT_PATHS['models'] / f'best_model_info.json'
            import json
            with open(info_path, 'w', encoding='utf-8') as f:
                json.dump(model_info, f, indent=2, ensure_ascii=False)

    def make_prediction(self, features: Dict) -> float:
        """
        使用最佳模型进行预测

        Args:
            features: 特征字典

        Returns:
            预测值
        """
        if self.best_model is None:
            raise ValueError("没有可用的最佳模型")

        # 创建特征DataFrame
        features_df = pd.DataFrame([features])

        # 确保特征顺序与训练时一致
        expected_features = self.results['data_info']['features']
        missing_features = set(expected_features) - set(features_df.columns)
        extra_features = set(features_df.columns) - set(expected_features)

        if missing_features:
            print(f"警告: 缺少特征: {missing_features}")
            # 添加缺失的特征（设为0）
            for feature in missing_features:
                features_df[feature] = 0

        if extra_features:
            print(f"警告: 多余的特征: {extra_features}")
            # 删除多余的特征
            features_df = features_df[expected_features]

        # 进行预测
        prediction = self.best_model.predict(features_df)[0]

        # 如果是对数尺度，转换回原始尺度
        if self.results['data_info']['use_log_target']:
            prediction = np.exp(prediction)

        return prediction

    def get_model_results(self) -> Dict:
        """获取模型结果"""
        return self.results


# 方便的函数接口
def build_models(df: pd.DataFrame, use_log_target: bool = True) -> Tuple[Any, Dict]:
    """
    快速构建模型的函数接口

    Args:
        df: 输入数据
        use_log_target: 是否使用对数变换后的目标变量

    Returns:
        (最佳模型, 模型结果)
    """
    builder = ModelBuilder(df)
    results = builder.build_all_models(use_log_target)
    return builder.best_model, results