# src/visualization.py
"""
可视化模块 - 负责创建各种图表和报告
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Union, Any
import warnings
from matplotlib import cm
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .config import *
from .utils import timer, data_logger, setup_visualization

warnings.filterwarnings('ignore')
setup_visualization()


class Visualizer:
    """可视化器"""

    def __init__(self, df: pd.DataFrame = None):
        """
        初始化可视化器

        Args:
            df: 数据（可选）
        """
        self.df = df
        self.target_col = ANALYSIS_PARAMS['target_column']
        self.color_palette = sns.color_palette(VISUALIZATION_PARAMS['color_palette'])

    def set_data(self, df: pd.DataFrame):
        """设置数据"""
        self.df = df.copy()

    def create_quarterly_performance_chart(self):
        """创建季度业绩图表"""
        print("\n8. 创建季度业绩图表...")

        if self.df is None:
            return

        # 示例数据
        quarters = ['Q1', 'Q2', 'Q3', 'Q4']
        sales = [1200, 1500, 1300, 1400]

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.bar(quarters, sales, color='skyblue', alpha=0.7)
        ax.set_title('2025年季度业绩', fontsize=14, pad=20)
        ax.set_xlabel('季度')
        ax.set_ylabel('销售额（万元）')
        ax.grid(True, alpha=0.3)

        # 添加数值标签
        for i, v in enumerate(sales):
            ax.text(i, v + 50, str(v), ha='center', va='bottom')

        save_path = OUTPUT_PATHS['figures'] / 'quarterly_performance.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  已保存: {save_path}")

    def create_business_map_chart(self):
        """创建业务地图图表"""
        print("\n9. 创建业务地图图表...")

        if self.df is None:
            return

        # 示例数据
        locations = ['深圳', '广州', '上海', '北京']
        sales = [1200, 1500, 1300, 1400]

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.bar(locations, sales, color='lightgreen', alpha=0.7)
        ax.set_title('2025年业务地图', fontsize=14, pad=20)
        ax.set_xlabel('城市')
        ax.set_ylabel('销售额（万元）')
        ax.grid(True, alpha=0.3)

        # 添加数值标签
        for i, v in enumerate(sales):
            ax.text(i, v + 50, str(v), ha='center', va='bottom')

        save_path = OUTPUT_PATHS['figures'] / 'business_map.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  已保存: {save_path}")

    def create_sales_comparison_chart(self):
        """创建销售比较图表"""
        print("\n10. 创建销售比较图表...")

        if self.df is None:
            return

        # 示例数据
        products = ['产品A', '产品B', '产品C', '产品D']
        sales_2024 = [1200, 1500, 1300, 1400]
        sales_2025 = [1300, 1600, 1400, 1500]

        fig, ax = plt.subplots(figsize=(10, 6))

        bar_width = 0.35
        index = np.arange(len(products))

        bars1 = ax.bar(index, sales_2024, bar_width, label='2024年', color='skyblue', alpha=0.7)
        bars2 = ax.bar(index + bar_width, sales_2025, bar_width, label='2025年', color='lightgreen', alpha=0.7)

        ax.set_title('2024 vs 2025年销售比较', fontsize=14, pad=20)
        ax.set_xlabel('产品')
        ax.set_ylabel('销售额（万元）')
        ax.set_xticks(index + bar_width / 2)
        ax.set_xticklabels(products)
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 添加数值标签
        for bar in bars1 + bars2:
            yval = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, yval + 50, round(yval, 2),
                    ha='center', va='bottom')

        save_path = OUTPUT_PATHS['figures'] / 'sales_comparison.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  已保存: {save_path}")

    def create_member_consumption_pie_chart(self):
        """创建会员消费占比饼图"""
        print("\n12. 创建会员消费占比饼图...")

        if self.df is None:
            return

        # 示例数据
        member_data = {'钻石会员': 345, '黄金会员': 891, '白银会员': 2177, '普通会员': 10892}
        member_types = list(member_data.keys())
        member_counts = list(member_data.values())

        fig, ax = plt.subplots(figsize=(8, 8))

        wedges, texts, autotexts = ax.pie(member_counts, labels=member_types, autopct='%1.1f%%',
                                        startangle=90, colors=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'],
                                        wedgeprops=dict(width=0.3))

        # 在中心添加总数
        total = sum(member_counts)
        center_circle = plt.Circle((0,0),0.7,color='white')
        ax.add_artist(center_circle)
        ax.text(0, 0, f'总计\n{total:.0f}', ha='center', va='center', 
                fontsize=16, fontweight='bold')

        # 设置标签样式
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontsize(10)

        ax.set_title('会员消费占比', fontsize=14, pad=20)
        plt.axis('equal')

        save_path = OUTPUT_PATHS['figures'] / 'member_consumption_pie.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  已保存: {save_path}")

    def create_comprehensive_dashboard(self):
        """创建综合仪表板"""
        print("\n11. 创建综合仪表板...")

        if self.df is None:
            return

        # 创建大数字显示
        total_amount = self.df[self.target_col].sum()
        completion_rate = 0.82  # 示例完成率

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        # 大数字显示
        axes[0, 0].text(0.5, 0.5, f'{total_amount:.2f}', 
                       ha='center', va='center', fontsize=48, fontweight='bold',
                       color='blue')
        axes[0, 0].set_xlim(0, 1)
        axes[0, 0].set_ylim(0, 1)
        axes[0, 0].set_xticks([])
        axes[0, 0].set_yticks([])
        axes[0, 0].set_title('2025年交易总金额（万元）', fontsize=14, pad=20)

        # 完成率环形图
        circle = plt.Circle((0.5, 0.5), 0.4, fill=False)
        axes[0, 1].add_patch(circle)
        axes[0, 1].text(0.5, 0.5, f'{completion_rate*100:.0f}%', 
                       ha='center', va='center', fontsize=24, fontweight='bold')
        axes[0, 1].set_xlim(0, 1)
        axes[0, 1].set_ylim(0, 1)
        axes[0, 1].set_xticks([])
        axes[0, 1].set_yticks([])
        axes[0, 1].set_title('本年业绩指标完成度', fontsize=14, pad=20)

        # 品牌指标完成情况
        brand_data = {'品牌一': (320, 500), '品牌二': (690, 1000), '品牌三': (275, 200),
                     '品牌四': (700, 1000), '品牌五': (265, 500), '品牌六': (400, 500)}
        brands = list(brand_data.keys())
        actual_values = [v[0] for v in brand_data.values()]
        target_values = [v[1] for v in brand_data.values()]

        x_pos = range(len(brands))
        axes[1, 0].bar(x_pos, actual_values, color='skyblue', alpha=0.7, label='实际')
        axes[1, 0].bar(x_pos, target_values, color='lightgray', alpha=0.7, label='目标')
        axes[1, 0].set_xticks(x_pos)
        axes[1, 0].set_xticklabels(brands, rotation=45)
        axes[1, 0].set_ylabel('数量')
        axes[1, 0].set_title('品牌指标完成情况')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # 新增会员统计
        member_stats = {'钻石会员': 345, '黄金会员': 891, '白银会员': 2177, '普通会员': 10892}
        member_types = list(member_stats.keys())
        member_counts = list(member_stats.values())

        x_pos = range(len(member_types))
        axes[1, 1].bar(x_pos, member_counts, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'], alpha=0.7)
        axes[1, 1].set_xticks(x_pos)
        axes[1, 1].set_xticklabels(member_types)
        axes[1, 1].set_ylabel('人数')
        axes[1, 1].set_title('2025年新增会员统计')
        axes[1, 1].grid(True, alpha=0.3)

        # 库存利用率等指标
        metrics = ['库存利用率', '物流覆盖率', '月均订单量', '月均出货量']
        values = [87.95, 92.31, 4.26, 3.55]
        units = ['%', '%', '万', '万']

        for i, (metric, value, unit) in enumerate(zip(metrics, values, units)):
            axes[1, 2].text(0.1 + i * 0.2, 0.8, metric, ha='left', va='top', fontsize=10)
            axes[1, 2].text(0.1 + i * 0.2, 0.7, f'{value}{unit}', ha='left', va='top', fontsize=12, fontweight='bold')
            axes[1, 2].add_patch(plt.Rectangle((0.1 + i * 0.2, 0.6), 0.18, 0.1, facecolor='lightblue', alpha=0.3))

        axes[1, 2].set_xlim(0, 1)
        axes[1, 2].set_ylim(0, 1)
        axes[1, 2].set_xticks([])
        axes[1, 2].set_yticks([])
        axes[1, 2].set_title('运营指标')

        plt.suptitle('年终数据分析总结', fontsize=18, y=0.98)
        plt.tight_layout()

        save_path = OUTPUT_PATHS['figures'] / 'comprehensive_dashboard.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  已保存: {save_path}")

    def create_comprehensive_report(self) -> Dict:
        """
        创建综合可视化报告

        Returns:
            报告信息字典
        """
        if self.df is None:
            print("没有数据可可视化")
            return {}

        print("=" * 80)
        print("创建综合可视化报告")
        print("=" * 80)

        report_info = {
            'charts_created': [],
            'files_saved': []
        }

        # 创建各种图表
        self.create_distribution_charts()
        report_info['charts_created'].append('distribution_charts')

        self.create_spatial_analysis_charts()
        report_info['charts_created'].append('spatial_analysis_charts')

        self.create_feature_relationship_charts()
        report_info['charts_created'].append('feature_relationship_charts')

        self.create_categorical_analysis_charts()
        report_info['charts_created'].append('categorical_analysis_charts')

        self.create_correlation_analysis_charts()
        report_info['charts_created'].append('correlation_analysis_charts')

        self.create_interactive_dashboard()
        report_info['charts_created'].append('interactive_dashboard')

        # 新增的图表
        self.create_quarterly_performance_chart()
        report_info['charts_created'].append('quarterly_performance_chart')

        self.create_business_map_chart()
        report_info['charts_created'].append('business_map_chart')

        self.create_sales_comparison_chart()
        report_info['charts_created'].append('sales_comparison_chart')

        self.create_member_consumption_pie_chart()
        report_info['charts_created'].append('member_consumption_pie_chart')

        self.create_comprehensive_dashboard()
        report_info['charts_created'].append('comprehensive_dashboard')

        # 创建总结报告
        self.create_summary_report()

        print(f"\n可视化报告创建完成!")
        print(f"共创建 {len(report_info['charts_created'])} 类图表")
        print("=" * 80)

        data_logger.log(
            "visualization",
            f"创建了综合可视化报告，包含{len(report_info['charts_created'])}类图表"
        )

        return report_info

    def create_distribution_charts(self):
        """创建分布图表"""
        print("\n1. 创建分布图表...")

        if self.target_col not in self.df.columns:
            return

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        # 1. 房价直方图
        axes[0, 0].hist(self.df[self.target_col], bins=50, edgecolor='black', alpha=0.7)
        axes[0, 0].set_title('房价分布直方图')
        axes[0, 0].set_xlabel('房价（万元/㎡）')
        axes[0, 0].set_ylabel('频数')
        axes[0, 0].grid(True, alpha=0.3)

        # 添加统计信息
        mean_price = self.df[self.target_col].mean()
        median_price = self.df[self.target_col].median()
        axes[0, 0].axvline(mean_price, color='r', linestyle='--', alpha=0.7, label=f'均值: {mean_price:.2f}')
        axes[0, 0].axvline(median_price, color='g', linestyle='--', alpha=0.7, label=f'中位数: {median_price:.2f}')
        axes[0, 0].legend()

        # 2. 房价箱线图
        axes[0, 1].boxplot(self.df[self.target_col])
        axes[0, 1].set_title('房价箱线图')
        axes[0, 1].set_ylabel('房价（万元/㎡）')
        axes[0, 1].grid(True, alpha=0.3)

        # 3. 房价密度图
        sns.kdeplot(self.df[self.target_col], ax=axes[0, 2], fill=True, alpha=0.6)
        axes[0, 2].set_title('房价密度图')
        axes[0, 2].set_xlabel('房价（万元/㎡）')
        axes[0, 2].set_ylabel('密度')
        axes[0, 2].grid(True, alpha=0.3)

        # 4. 面积分布
        if 'AREA' in self.df.columns:
            axes[1, 0].hist(self.df['AREA'], bins=50, edgecolor='black', alpha=0.7)
            axes[1, 0].set_title('面积分布直方图')
            axes[1, 0].set_xlabel('面积（㎡）')
            axes[1, 0].set_ylabel('频数')
            axes[1, 0].grid(True, alpha=0.3)

        # 5. 房间数分布
        if 'roomnum' in self.df.columns:
            room_counts = self.df['roomnum'].value_counts().sort_index()
            axes[1, 1].bar(room_counts.index.astype(str), room_counts.values, alpha=0.7)
            axes[1, 1].set_title('房间数分布')
            axes[1, 1].set_xlabel('房间数')
            axes[1, 1].set_ylabel('频数')
            axes[1, 1].grid(True, alpha=0.3)

        # 6. 对数变换后的房价分布
        if (self.df[self.target_col] > 0).all():
            log_price = np.log(self.df[self.target_col])
            axes[1, 2].hist(log_price, bins=50, edgecolor='black', alpha=0.7)
            axes[1, 2].set_title('对数房价分布')
            axes[1, 2].set_xlabel('log(房价)')
            axes[1, 2].set_ylabel('频数')
            axes[1, 2].grid(True, alpha=0.3)

        plt.suptitle('数据分布分析', fontsize=16)
        plt.tight_layout()

        save_path = OUTPUT_PATHS['figures'] / 'distribution_analysis.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  已保存: {save_path}")

    def create_spatial_analysis_charts(self):
        """创建空间分析图表"""
        print("\n2. 创建空间分析图表...")

        if 'district' not in self.df.columns or self.target_col not in self.df.columns:
            return

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 1. 各区域房源数量
        district_counts = self.df['district'].value_counts()
        axes[0, 0].bar(district_counts.index, district_counts.values, alpha=0.7)
        axes[0, 0].set_title('各区域房源数量')
        axes[0, 0].set_xlabel('区域')
        axes[0, 0].set_ylabel('房源数量')
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].grid(True, alpha=0.3)

        # 添加数值标签
        for i, v in enumerate(district_counts.values):
            axes[0, 0].text(i, v, str(v), ha='center', va='bottom')

        # 2. 各区域平均房价
        district_means = self.df.groupby('district')[self.target_col].mean().sort_values(ascending=False)
        colors = cm.viridis(np.linspace(0, 1, len(district_means)))
        axes[0, 1].bar(district_means.index, district_means.values, color=colors, alpha=0.7)
        axes[0, 1].set_title('各区域平均房价')
        axes[0, 1].set_xlabel('区域')
        axes[0, 1].set_ylabel('平均房价（万元/㎡）')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(True, alpha=0.3)

        for i, v in enumerate(district_means.values):
            axes[0, 1].text(i, v, f'{v:.1f}', ha='center', va='bottom')

        # 3. 区域房价箱线图
        if len(self.df['district'].unique()) <= 15:
            self.df.boxplot(column=self.target_col, by='district', ax=axes[1, 0], grid=False)
        else:
            # 区域太多时使用小提琴图
            district_order = self.df.groupby('district')[self.target_col].median().sort_values().index
            sns.violinplot(x='district', y=self.target_col, data=self.df,
                           ax=axes[1, 0], order=district_order)

        axes[1, 0].set_title('各区域房价分布')
        axes[1, 0].set_xlabel('区域')
        axes[1, 0].set_ylabel('房价（万元/㎡）')
        axes[1, 0].tick_params(axis='x', rotation=45)

        # 4. 区域热力图（平均房价）
        pivot_data = self.df.pivot_table(
            values=self.target_col,
            index='district',
            aggfunc=['mean', 'count', 'std']
        ).round(2)

        # 创建热力图数据
        heatmap_data = pivot_data[('mean', self.target_col)].values.reshape(-1, 1)

        im = axes[1, 1].imshow(heatmap_data, cmap='YlOrRd', aspect='auto')
        axes[1, 1].set_yticks(range(len(pivot_data)))
        axes[1, 1].set_yticklabels(pivot_data.index)
        axes[1, 1].set_title('区域房价热力图（平均值）')
        axes[1, 1].set_xlabel('')
        axes[1, 1].set_xticks([])

        # 添加颜色条
        plt.colorbar(im, ax=axes[1, 1])

        # 添加数值标签
        for i in range(len(pivot_data)):
            value = heatmap_data[i, 0]
            axes[1, 1].text(0, i, f'{value:.1f}', ha='center', va='center',
                            color='white' if value > heatmap_data.mean() else 'black',
                            fontweight='bold')

        plt.suptitle('空间分析（按区域）', fontsize=16)
        plt.tight_layout()

        save_path = OUTPUT_PATHS['figures'] / 'spatial_analysis.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  已保存: {save_path}")

    def create_feature_relationship_charts(self):
        """创建特征关系图表"""
        print("\n3. 创建特征关系图表...")

        if self.target_col not in self.df.columns:
            return

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        # 1. 面积 vs 房价
        if 'AREA' in self.df.columns:
            axes[0, 0].scatter(self.df['AREA'], self.df[self.target_col], alpha=0.5, s=10)
            axes[0, 0].set_title('面积 vs 房价')
            axes[0, 0].set_xlabel('面积（㎡）')
            axes[0, 0].set_ylabel('房价（万元/㎡）')
            axes[0, 0].grid(True, alpha=0.3)

            # 添加回归线
            try:
                z = np.polyfit(self.df['AREA'], self.df[self.target_col], 1)
                p = np.poly1d(z)
                x_range = np.linspace(self.df['AREA'].min(), self.df['AREA'].max(), 100)
                axes[0, 0].plot(x_range, p(x_range), "r--", alpha=0.8, label=f'y = {z[0]:.3f}x + {z[1]:.3f}')
                axes[0, 0].legend()
            except:
                pass

        # 2. 对数面积 vs 对数房价
        if 'AREA' in self.df.columns and (self.df['AREA'] > 0).all() and (self.df[self.target_col] > 0).all():
            axes[0, 1].scatter(np.log(self.df['AREA']), np.log(self.df[self.target_col]), alpha=0.5, s=10)
            axes[0, 1].set_title('log(面积) vs log(房价)')
            axes[0, 1].set_xlabel('log(面积)')
            axes[0, 1].set_ylabel('log(房价)')
            axes[0, 1].grid(True, alpha=0.3)

        # 3. 房间数 vs 房价
        if 'roomnum' in self.df.columns:
            room_means = self.df.groupby('roomnum')[self.target_col].mean()
            axes[0, 2].plot(room_means.index, room_means.values, marker='o', linewidth=2, markersize=8)
            axes[0, 2].set_title('房间数 vs 平均房价')
            axes[0, 2].set_xlabel('房间数')
            axes[0, 2].set_ylabel('平均房价（万元/㎡）')
            axes[0, 2].grid(True, alpha=0.3)

            # 添加数值标签
            for i, (x, y) in enumerate(zip(room_means.index, room_means.values)):
                axes[0, 2].text(x, y, f'{y:.1f}', ha='center', va='bottom')

        # 4. 厅数 vs 房价
        if 'hall' in self.df.columns:
            hall_means = self.df.groupby('hall')[self.target_col].mean()
            axes[1, 0].bar(hall_means.index.astype(str), hall_means.values, alpha=0.7)
            axes[1, 0].set_title('厅数 vs 平均房价')
            axes[1, 0].set_xlabel('厅数')
            axes[1, 0].set_ylabel('平均房价（万元/㎡）')
            axes[1, 0].grid(True, alpha=0.3)

        # 5. 楼层 vs 房价
        if 'C_floor' in self.df.columns:
            floor_means = self.df.groupby('C_floor')[self.target_col].mean()
            axes[1, 1].bar(floor_means.index, floor_means.values, alpha=0.7)
            axes[1, 1].set_title('楼层 vs 平均房价')
            axes[1, 1].set_xlabel('楼层')
            axes[1, 1].set_ylabel('平均房价（万元/㎡）')
            axes[1, 1].grid(True, alpha=0.3)

        # 6. 面积分位数 vs 房价
        if 'AREA' in self.df.columns:
            self.df['area_quantile'] = pd.qcut(self.df['AREA'], q=10, duplicates='drop')
            area_quantile_means = self.df.groupby('area_quantile')[self.target_col].mean()

            # 使用区间中点作为x轴
            x_labels = [f'{interval.left:.0f}-{interval.right:.0f}'
                        for interval in area_quantile_means.index]
            x_pos = range(len(x_labels))

            axes[1, 2].plot(x_pos, area_quantile_means.values, marker='o', linewidth=2)
            axes[1, 2].set_title('面积分位数 vs 平均房价')
            axes[1, 2].set_xlabel('面积区间（㎡）')
            axes[1, 2].set_ylabel('平均房价（万元/㎡）')
            axes[1, 2].set_xticks(x_pos)
            axes[1, 2].set_xticklabels(x_labels, rotation=45)
            axes[1, 2].grid(True, alpha=0.3)

            # 删除临时列
            self.df = self.df.drop(columns=['area_quantile'])

        plt.suptitle('特征与房价关系分析', fontsize=16)
        plt.tight_layout()

        save_path = OUTPUT_PATHS['figures'] / 'feature_relationships.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"  已保存: {save_path}")

    def create_categorical_analysis_charts(self):
        """创建分类分析图表"""
        print("\n4. 创建分类分析图表...")

        # 检查必要的列
        required_cols = ['school', 'subway', self.target_col]
        if not all(col in self.df.columns for col in required_cols):
            return

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        # 1. 学区房 vs 非学区房
        school_means = self.df.groupby('school')[self.target_col].mean()
        axes[0, 0].bar(['非学区房', '学区房'], school_means.values,
                       color=['lightblue', 'lightcoral'], alpha=0.7)
        axes[0, 0].set_title('学区房 vs 非学区房平均房价')
        axes[0, 0].set_ylabel('平均房价（万元/㎡）')
        axes[0, 0].grid(True, alpha=0.3)

        for i, v in enumerate(school_means.values):
            axes[0, 0].text(i, v, f'{v:.1f}', ha='center', va='bottom', fontweight='bold')

        # 2. 地铁房 vs 非地铁房
        subway_means = self.df.groupby('subway')[self.target_col].mean()
        axes[0, 1].bar(['非地铁房', '地铁房'], subway_means.values,
                       color=['lightgreen', 'gold'], alpha=0.7)
        axes[0, 1].set_title('地铁房 vs 非地铁房平均房价')
        axes[0, 1].set_ylabel('平均房价（万元/㎡）')
        axes[0, 1].grid(True, alpha=0.3)

        for i, v in enumerate(subway_means.values):
            axes[0, 1].text(i, v, f'{v:.1f}', ha='center', va='bottom', fontweight='bold')

        # 3. 学区与地铁组合
        if 'school' in self.df.columns and 'subway' in self.df.columns:
            combo_means = self.df.groupby(['school', 'subway'])[self.target_col].mean().unstack()

            x = np.arange(2)  # 学区房/非学区房
            width = 0.35

            axes[0, 2].bar(x - width / 2, combo_means.iloc[:, 0].values, width,
                           label='非地铁房', alpha=0.7)
            axes[0, 2].bar(x + width / 2, combo_means.iloc[:, 1].values, width,
                           label='地铁房', alpha=0.7)

            axes[0, 2].set_title('学区与地铁组合平均房价')
            axes[0, 2].set_xlabel('是否学区房')
            axes[0, 2].set_xticks(x)
            axes[0, 2].set_xticklabels(['非学区房', '学区房'])
            axes[0, 2].set_ylabel('平均房价（万元/㎡）')
            axes[0, 2].legend()
            axes[0, 2].grid(True, alpha=0.3)

        # 4. 区域与学区交互（条形图）
        if 'district' in self.df.columns:
            # 准备数据
            districts = sorted(self.df['district'].unique())

            non_school_means = []
            school_means = []

            for district in districts:
                district_data = self.df[self.df['district'] == district]
                non_school_mean = district_data[district_data['school'] == 0][self.target_col].mean()
                school_mean = district_data[district_data['school'] == 1][self.target_col].mean()
                non_school_means.append(non_school_mean)
                school_means.append(school_mean)

            x = np.arange(len(districts))
            width = 0.35

            axes[1, 0].bar(x - width / 2, non_school_means, width, label='非学区房', alpha=0.7)
            axes[1, 0].bar(x + width / 2, school_means, width, label='学区房', alpha=0.7)

            axes[1, 0].set_xlabel('区域')
            axes[1, 0].set_ylabel('平均房价（万元/㎡）')
            axes[1, 0].set_title('各区域学区房与非学区房对比')
            axes[1, 0].set_xticks(x)
            axes[1, 0].set_xticklabels(districts, rotation=45)
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)

        # 5. 学区房箱线图
        if 'school' in self.df.columns:
            self.df.boxplot(column=self.target_col, by='school', ax=axes[1, 1], grid=False)
            axes[1, 1].set_title('学区房房价分布')
            axes[1, 1].set_xlabel('是否学区房 (0:否, 1:是)')
            axes[1, 1].set_ylabel('房价（万元/㎡）')
            axes[1, 1].grid(True, alpha=0.3)

        # 6. 地铁房箱线图
        if 'subway' in self.df.columns:
            self.df.boxplot(column=self.target_col, by='subway', ax=axes[1, 2], grid=False)
            axes[1, 2].set_title('地铁房房价分布')
            axes[1, 2].set_xlabel('是否靠近地铁 (0:否, 1:是)')
            axes[1, 2].set_ylabel('房价（万元/㎡）')
            axes[1, 2].grid(True, alpha=0.3)

        plt.suptitle('分类变量分析', fontsize=16)
        plt.tight_layout()

        save_path = OUTPUT_PATHS['figures'] / 'categorical_analysis.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  已保存: {save_path}")

    def create_correlation_analysis_charts(self):
        """创建相关性分析图表"""
        print("\n5. 创建相关性分析图表...")

        # 选择数值型列
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()

        if len(numeric_cols) <= 1:
            return

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # 1. 相关性热力图
        corr_matrix = self.df[numeric_cols].corr()

        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f",
                    cmap='coolwarm', center=0, square=True,
                    linewidths=1, cbar_kws={"shrink": 0.8}, ax=axes[0, 0])
        axes[0, 0].set_title('变量相关性热力图')

        # 2. 与目标变量的相关性条形图
        if self.target_col in numeric_cols:
            target_corr = corr_matrix[self.target_col].drop(self.target_col).sort_values()

            colors = ['red' if x < 0 else 'green' for x in target_corr.values]
            axes[0, 1].barh(range(len(target_corr)), target_corr.values, color=colors, alpha=0.7)
            axes[0, 1].set_yticks(range(len(target_corr)))
            axes[0, 1].set_yticklabels(target_corr.index)
            axes[0, 1].set_xlabel('相关系数')
            axes[0, 1].set_title(f'各特征与{self.target_col}的相关性')
            axes[0, 1].axvline(x=0, color='black', linestyle='-', linewidth=0.5)
            axes[0, 1].grid(True, alpha=0.3)

            # 添加数值标签
            for i, v in enumerate(target_corr.values):
                color = 'white' if abs(v) > 0.5 else 'black'
                axes[0, 1].text(v, i, f' {v:.2f}', va='center', color=color, fontweight='bold')

        # 3. 散点图矩阵（最多6个变量）
        important_cols = [self.target_col] if self.target_col in numeric_cols else []

        # 添加与目标变量相关性最高的几个特征
        if self.target_col in numeric_cols:
            top_corr = corr_matrix[self.target_col].abs().sort_values(ascending=False)
            top_features = top_corr.index[1:4].tolist()  # 前3个（排除目标变量本身）
            important_cols.extend(top_features)

        # 确保不超过6个变量
        important_cols = important_cols[:6]

        if len(important_cols) >= 2:
            from pandas.plotting import scatter_matrix

            scatter_matrix(self.df[important_cols], alpha=0.5,
                           figsize=(12, 12), diagonal='hist', ax=axes[1, 0])
            axes[1, 0].set_title('散点图矩阵')
        else:
            axes[1, 0].text(0.5, 0.5, '变量不足，无法创建散点图矩阵',
                            ha='center', va='center', transform=axes[1, 0].transAxes)
            axes[1, 0].set_title('散点图矩阵')

        # 4. 相关性网络图（简化版）
        axes[1, 1].axis('off')
        axes[1, 1].set_title('相关性网络（前10个特征）')

        # 选择前10个与目标变量最相关的特征
        if self.target_col in numeric_cols:
            top_features = corr_matrix[self.target_col].abs().sort_values(ascending=False).index[1:11]
            sub_corr = corr_matrix.loc[top_features, top_features]

            # 创建简单的网络图
            n_features = len(top_features)
            angles = np.linspace(0, 2 * np.pi, n_features, endpoint=False).tolist()
            x = np.cos(angles)
            y = np.sin(angles)

            # 绘制点
            axes[1, 1].scatter(x, y, s=200, alpha=0.6)

            # 添加标签
            for i, (xi, yi, label) in enumerate(zip(x, y, top_features)):
                axes[1, 1].text(xi * 1.1, yi * 1.1, label, ha='center', va='center',
                                fontsize=8, rotation=angles[i] * 180 / np.pi)

            # 绘制连线（只显示相关性大于0.3的）
            for i in range(n_features):
                for j in range(i + 1, n_features):
                    corr_value = sub_corr.iloc[i, j]
                    if abs(corr_value) > 0.3:
                        color = 'red' if corr_value < 0 else 'green'
                        alpha = min(abs(corr_value), 0.8)
                        axes[1, 1].plot([x[i], x[j]], [y[i], y[j]], color=color,
                                        alpha=alpha, linewidth=abs(corr_value) * 3)

        plt.suptitle('相关性分析', fontsize=16)
        plt.tight_layout()

        save_path = OUTPUT_PATHS['figures'] / 'correlation_analysis.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  已保存: {save_path}")

    def create_interactive_dashboard(self):
        """创建交互式仪表板（Plotly）"""
        print("\n6. 创建交互式仪表板...")

        try:
            # 1. 区域房价分布图
            if 'district' in self.df.columns and self.target_col in self.df.columns:
                district_stats = self.df.groupby('district').agg({
                    self.target_col: ['mean', 'count', 'std']
                }).round(2)

                district_stats.columns = ['平均房价', '房源数量', '房价标准差']
                district_stats = district_stats.reset_index()

                # 创建条形图
                fig1 = px.bar(district_stats, x='district', y='平均房价',
                              title='各区域平均房价',
                              color='平均房价', color_continuous_scale='Viridis',
                              hover_data=['房源数量', '房价标准差'])
                fig1.update_layout(xaxis_title='区域', yaxis_title='平均房价（万元/㎡）')

                # 保存为HTML
                html_path1 = OUTPUT_PATHS['figures'] / 'interactive_district_prices.html'
                fig1.write_html(html_path1)
                print(f"  交互式图表1已保存: {html_path1}")

            # 2. 面与房价散点图
            if 'AREA' in self.df.columns and self.target_col in self.df.columns:
                fig2 = px.scatter(self.df, x='AREA', y=self.target_col,
                                  color='district' if 'district' in self.df.columns else None,
                                  title='面积 vs 房价',
                                  hover_data=['roomnum', 'hall', 'school', 'subway']
                                  if all(col in self.df.columns for col in ['roomnum', 'hall', 'school', 'subway'])
                                  else None,
                                  opacity=0.6)
                fig2.update_layout(xaxis_title='面积（㎡）', yaxis_title='房价（万元/㎡）')

                html_path2 = OUTPUT_PATHS['figures'] / 'interactive_area_price.html'
                fig2.write_html(html_path2)
                print(f"  交互式图表2已保存: {html_path2}")

            # 3. 交互式热力图
            numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
            if len(numeric_cols) > 1:
                corr_matrix = self.df[numeric_cols].corr().round(3)

                fig3 = px.imshow(corr_matrix,
                                 labels=dict(x="特征", y="特征", color="相关系数"),
                                 x=corr_matrix.columns,
                                 y=corr_matrix.columns,
                                 title='变量相关性热力图',
                                 color_continuous_scale='RdBu',
                                 zmin=-1, zmax=1)
                fig3.update_xaxes(side="bottom")

                html_path3 = OUTPUT_PATHS['figures'] / 'interactive_correlation.html'
                fig3.write_html(html_path3)
                print(f"  交互式图表3已保存: {html_path3}")

            print("  交互式仪表板创建完成!")

        except ImportError:
            print("  Plotly未安装，跳过交互式图表创建")
            print("  如需使用，请运行: pip install plotly")
        except Exception as e:
            print(f"  创建交互式图表时出错: {e}")

    def create_summary_report(self):
        """创建总结报告"""
        print("\n7. 创建总结报告...")

        # 创建Markdown报告
        report_content = f"""# 深圳市二手房房价分析报告

## 项目概述
- 分析时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
- 数据样本数: {len(self.df)}
- 特征数量: {len(self.df.columns)}

## 关键发现

### 1. 房价分布特征
"""

        if self.target_col in self.df.columns:
            target_stats = self.df[self.target_col].describe()
            report_content += f"""
- 平均房价: {target_stats['mean']:.2f} 万元/㎡
- 房价中位数: {target_stats['50%']:.2f} 万元/㎡
- 房价标准差: {target_stats['std']:.2f} 万元/㎡
- 房价范围: {target_stats['min']:.2f} - {target_stats['max']:.2f} 万元/㎡
- 偏度: {self.df[self.target_col].skew():.2f} (右偏分布)
"""

        report_content += """
### 2. 区域分析
"""

        if 'district' in self.df.columns and self.target_col in self.df.columns:
            district_means = self.df.groupby('district')[self.target_col].mean().sort_values(ascending=False)
            top_3 = district_means.head(3)
            bottom_3 = district_means.tail(3)

            report_content += f"""
- **房价最高区域**: 
"""
            for district, price in top_3.items():
                report_content += f"  - {district}: {price:.2f} 万元/㎡\n"

            report_content += f"""
- **房价最低区域**: 
"""
            for district, price in bottom_3.items():
                report_content += f"  - {district}: {price:.2f} 万元/㎡\n"

        report_content += """
### 3. 影响因素分析
"""

        # 学区影响
        if 'school' in self.df.columns and self.target_col in self.df.columns:
            school_effect = self.df.groupby('school')[self.target_col].mean()
            if len(school_effect) == 2:
                premium = ((school_effect[1] - school_effect[0]) / school_effect[0] * 100)
                report_content += f"- **学区房溢价**: {premium:.1f}%\n"

        # 地铁影响
        if 'subway' in self.df.columns and self.target_col in self.df.columns:
            subway_effect = self.df.groupby('subway')[self.target_col].mean()
            if len(subway_effect) == 2:
                premium = ((subway_effect[1] - subway_effect[0]) / subway_effect[0] * 100)
                report_content += f"- **地铁房溢价**: {premium:.1f}%\n"

        # 面积相关性
        if 'AREA' in self.df.columns and self.target_col in self.df.columns:
            corr = self.df['AREA'].corr(self.df[self.target_col])
            report_content += f"- **面积与房价相关性**: {corr:.3f}\n"

        report_content += """
### 4. 户型分析
"""

        if 'roomnum' in self.df.columns:
            room_dist = self.df['roomnum'].value_counts().head(3)
            report_content += "- **最常见的户型**:\n"
            for rooms, count in room_dist.items():
                percentage = count / len(self.df) * 100
                report_content += f"  - {rooms}房: {percentage:.1f}%\n"

        report_content += """
## 可视化图表

本报告生成了以下可视化图表:
1. 数据分布分析 (`distribution_analysis.png`)
2. 空间分析 (`spatial_analysis.png`)
3. 特征关系分析 (`feature_relationships.png`)
4. 分类变量分析 (`categorical_analysis.png`)
5. 相关性分析 (`correlation_analysis.png`)
6. 模型性能比较 (`model_comparison.png`)
7. 特征重要性分析 (`feature_importance.png`)
8. 残差分析 (`residual_analysis.png`)

## 建模建议

1. **数据预处理**: 对房价进行对数变换以处理右偏分布
2. **特征工程**: 创建区域哑变量、交互特征、多项式特征
3. **模型选择**: 推荐使用随机森林或梯度提升树
4. **验证策略**: 使用交叉验证，特别注意区域分层
5. **业务应用**: 可用于房价预测、区域价值评估、投资决策支持

## 数据质量说明

- 数据已进行清洗，处理了缺失值和异常值
- 分类变量已进行标准化编码
- 数值变量已进行必要的数据变换
- 所有分析基于清洗后的数据

---
*报告自动生成 - 深圳市二手房房价分析项目*
"""

        # 保存报告
        report_path = OUTPUT_PATHS['reports'] / 'summary_report.md'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_content)

        print(f"  总结报告已保存: {report_path}")


# 方便的函数接口
def create_visualizations(df: pd.DataFrame) -> Dict:
    """
    快速创建可视化的函数接口

    Args:
        df: 输入数据

    Returns:
        可视化报告信息
    """
    visualizer = Visualizer(df)
    return visualizer.create_comprehensive_report()