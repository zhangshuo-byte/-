import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_auc_score


class ThreeWayNCROD:
    """
    3WNCROD: Outlier Detection Using Three-Way Neighborhood Characteristic Regions
    Based on the simulation logic described in the report.
    """

    def __init__(self, delta=0.2, alpha=0.15, beta=0.05, weights=None):
        """
        初始化参数:
        :param delta: 邻域半径 (Neighborhood Radius)
        :param alpha: 正域划分阈值 (Threshold for Positive Region)
        :param beta:  例外边界划分阈值 (Threshold for Exceptional Boundary)
        :param weights: 属性权重列表 (默认均权)
        """
        self.delta = delta
        self.alpha = alpha
        self.beta = beta
        self.weights = weights
        self.mnof_scores_ = None

    def _calculate_distance_matrix(self, column_data, is_categorical):
        """
        计算单属性的距离矩阵
        :param column_data: 单列数据
        :param is_categorical: 是否为类别型
        :return: 距离矩阵 (n_samples, n_samples)
        """
        data_reshaped = column_data.reshape(-1, 1)
        if is_categorical:
            # 类别型使用海明距离 (Hamming): 不同为1，相同为0
            dists = pdist(data_reshaped, metric='hamming')
        else:
            # 数值型使用欧氏距离 (Euclidean)
            dists = pdist(data_reshaped, metric='euclidean')
        return squareform(dists)

    def _get_region_score(self, neighbor_count, n_samples):
        """
        基于三支决策区域划分计算单属性的NDF (Neighborhood Deviation Factor)
        """
        # 计算相对邻域密度
        density = neighbor_count / n_samples

        # 三支区域划分逻辑 (Three-Way Partition)
        # 注意：这里逻辑是密度越高越正常(POS)，密度越低越异常(NEB)
        # 根据报告逻辑：
        # - Interior_Density > alpha -> POS (Normal) -> Score 0
        # - Interior_Density < beta  -> NEB (Outlier) -> Score 1
        # - Else -> NPB (Boundary) -> Score 0.5 (Fuzzy)

        if density > self.alpha:
            return 0.0  # POS: 确定正常
        elif density < self.beta:
            return 1.0  # NEB: 确定异常 (例外边界)
        else:
            return 0.5  # NPB: 延迟决策/边界

    def fit_predict(self, X_num, X_cat=None):
        """
        执行检测算法
        :param X_num: 数值型数据矩阵 (numpy array)
        :param X_cat: 类别型数据矩阵 (numpy array), 可选
        :return: MNOF 离群得分
        """
        n_samples = X_num.shape[0]

        # 1. 数据预处理：数值型归一化
        scaler = MinMaxScaler()
        X_num_scaled = scaler.fit_transform(X_num)

        # 合并处理列表
        attributes = []
        # 添加数值属性
        for i in range(X_num_scaled.shape[1]):
            attributes.append({'data': X_num_scaled[:, i], 'type': 'num'})

        # 添加类别属性
        if X_cat is not None:
            for i in range(X_cat.shape[1]):
                attributes.append({'data': X_cat[:, i], 'type': 'cat'})

        n_attrs = len(attributes)

        # 初始化权重 (如果未指定，则使用均权)
        if self.weights is None:
            weights = np.ones(n_attrs) / n_attrs
        else:
            weights = np.array(self.weights)

        # 2. 融合度量计算 (Fusion Measurement)
        # MNOF = Sum(w_i * NDF_i)
        mnof_scores = np.zeros(n_samples)

        for idx, attr in enumerate(attributes):
            # 2.1 计算距离矩阵
            dist_matrix = self._calculate_distance_matrix(attr['data'], attr['type'] == 'cat')

            # 2.2 邻域粒化 (Neighborhood Granulation)
            # 计算每个对象的邻域数 (距离 <= delta)
            # 对于类别型，海明距离1代表不同，0代表相同。delta需设为小于1的值(如0.1)来捕获相同值。
            # 对于数值型，直接使用欧氏距离比较。
            neighbor_counts = np.sum(dist_matrix <= self.delta, axis=1)

            # 2.3 三支区域划分与NDF计算
            ndf_scores = np.array([self._get_region_score(nc, n_samples) for nc in neighbor_counts])

            # 2.4 加权融合
            mnof_scores += weights[idx] * ndf_scores

        self.mnof_scores_ = mnof_scores
        return self.mnof_scores_


# ==========================================
# 仿真实验示例 (Simulation Demo)
# ==========================================
if __name__ == "__main__":
    # 1. 生成模拟混合数据 (Synthetic Mixed Data)
    np.random.seed(42)
    n_samples = 300
    n_outliers = 15

    # 生成正常数据 (Normal Data)
    # 数值型：两个高斯簇
    X_num_normal = np.vstack([
        np.random.normal(loc=0.2, scale=0.05, size=(n_samples // 2, 2)),
        np.random.normal(loc=0.8, scale=0.05, size=(n_samples // 2, 2))
    ])
    # 类别型：主要取值 0 和 1
    X_cat_normal = np.random.choice(a  = [0,1], size = (n_samples, 2), p = [0.5, 0.5])

    # 生成离群点 (Outliers)
    # 数值型：随机分布在整个空间
    X_num_outliers = np.random.uniform(low=0.0, high=1.0, size=(n_outliers, 2))
    # 类别型：稀有取值 2 (模拟异常类别)
    X_cat_outliers = np.random.choice(a  = [0,1,2], size = (n_outliers, 2), p = [0.1, 0.1, 0.8])

    # 合并数据
    X_num = np.vstack([X_num_normal, X_num_outliers])
    X_cat = np.vstack([X_cat_normal, X_cat_outliers])

    # 创建标签 (0: 正常, 1: 异常)
    y_true = np.array([0] *n_samples + [1] * n_outliers)

    print(f"Dataset created: {len(y_true)} samples ({n_outliers} outliers)")
    print("Numerical features shape:", X_num.shape)
    print("Categorical features shape:", X_cat.shape)

    # 2. 运行 3WNCROD 算法
    # 注意：delta 的选择对结果敏感，通常需要根据数据密度调整
    # 报告中提到类别属性处理优势，这里delta设为0.1足以区分海明距离(0或1)
    detector = ThreeWayNCROD(delta=0.15, alpha=0.1, beta=0.02)

    print("\nRunning 3WNCROD detection...")
    y_scores = detector.fit_predict(X_num, X_cat)

    # 3. 评估性能 (AUC)
    auc = roc_auc_score(y_true, y_scores)
    print(f"Detection Result (AUC): {auc:.4f}")

    # 打印部分得分
    print("\nTop 5 Outlier Scores (Candidates):")
    top_indices = np.argsort(y_scores)[::-1][:5]
    for i in top_indices:
        print(f"ID: {i}, Score: {y_scores[i]:.4f}, True Label: {y_true[i]}")