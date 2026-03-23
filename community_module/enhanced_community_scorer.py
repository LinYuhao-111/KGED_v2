"""
增强版社区异常检测器
- 社区划分（可选方法）：
    'relational_kmeans'（默认）：基于实体关系类型分布特征 + K-Means，产生语义社区
    'degree_bucket'：基于度数分桶 + 标签传播（旧方法，结构性社区）
- 转移矩阵：仅统计训练集中每个关系的社区跳转，避免数据泄露
- Laplace 平滑 + 长尾关系回退到全局矩阵
- 实体/关系枚举用全集（保证推理时覆盖所有 dev/test/anomaly 实体）
"""
import torch
import numpy as np
from collections import defaultdict


class EnhancedCommunityScorer:
    def __init__(self, lines, num_communities=24, device="cpu",
                 alpha_smooth=0.1, min_rel_count=10,
                 community_method='relational_kmeans'):
        """
        Args:
            lines: dict, {'train': [...], 'dev': [...], ...}
            num_communities: 社区数量
            device: 计算设备
            alpha_smooth: Laplace 平滑系数
            min_rel_count: 低于此数量的关系回退到全局矩阵
            community_method: 社区划分方法
                'relational_kmeans' （默认）：基于关系类型分布 + K-Means，语义社区
                'degree_bucket'：按度数分桶 + 标签传播，结构性社区（旧方法）
        """
        self.device = device
        self.num_communities = int(num_communities)
        self.alpha_smooth = alpha_smooth
        self.min_rel_count = min_rel_count
        self.community_method = community_method
        
        # 只使用训练集构建社区结构和转移矩阵，避免 dev/test/anomaly 数据泄露
        train_lines = lines.get("train", [])
        
        # 收集所有三元组用于实体/关系枚举（保证推理时覆盖全集，
        # 但社区结构和转移概率仅由 train 决定，不泄露测试目标）
        all_lines = []
        for k in ["train", "dev", "test", "anomaly"]:
            if k in lines:
                all_lines.extend(lines[k])
        
        # 提取实体和关系（全集，保证推理覆盖）
        entities = set()
        relations = set()
        for h, r, t in all_lines:
            entities.add(h)
            entities.add(t)
            relations.add(r)
        
        self.entities = entities
        self.relations = relations
        
        print(f"[EnhancedCommunityScorer] {len(entities)} entities, "
              f"{len(relations)} relations, {self.num_communities} communities")
        print(f"[EnhancedCommunityScorer] Building community structure from "
              f"{len(train_lines)} train triples only (no leakage), "
              f"method='{self.community_method}'")
        
        # Step 1: 社区划分（仅使用训练集，防止 anomaly 样本污染）
        self._build_communities(train_lines)
        
        # Step 2: 基于训练集构建转移矩阵（防止测试目标影响转移概率）
        self._build_transition_matrices(train_lines)
        
        # Step 3: 基于训练集计算全局矩阵用于长尾关系回退
        self._build_global_matrix(train_lines)
        
        print(f"[EnhancedCommunityScorer] Community distribution: "
              f"min={min(self.comm_sizes.values())}, "
              f"max={max(self.comm_sizes.values())}, "
              f"avg={np.mean(list(self.comm_sizes.values())):.1f}")

    def _build_communities(self, train_lines):
        """
        社区划分入口，根据 community_method 分派到具体实现：
          'relational_kmeans' — 关系类型分布特征 + K-Means（语义社区，默认）
          'degree_bucket'     — 度数分桶 + 标签传播（结构性社区，旧方法）
        """
        if self.community_method == 'relational_kmeans':
            self._build_communities_relational_kmeans(train_lines)
        else:
            self._build_communities_degree_bucket(train_lines)

    def _build_communities_relational_kmeans(self, train_lines):
        """
        基于关系类型分布特征向量的 K-Means 社区划分（语义社区）

        为每个实体构建 2*|R| 维特征向量：
          - 前 |R| 维：作为头实体参与各关系的频次（出边关系分布）
          - 后 |R| 维：作为尾实体参与各关系的频次（入边关系分布）
        L2 归一化后用 K-Means 聚类。

        物理含义：关系分布相似的实体（如"所有国家"、"所有人物"）会被
        聚类到同一社区，产生语义清晰的社区边界，远优于纯度数分层。
        """
        try:
            from sklearn.cluster import KMeans, MiniBatchKMeans
            from sklearn.preprocessing import normalize
        except ImportError:
            print("[EnhancedCommunityScorer] scikit-learn not found, "
                  "falling back to degree_bucket method")
            self._build_communities_degree_bucket(train_lines)
            return

        # 固定顺序的关系列表和实体列表
        rel_list = sorted(self.relations)
        rel2idx = {r: i for i, r in enumerate(rel_list)}
        num_rels = len(rel_list)

        entity_list = sorted(self.entities)
        ent2idx = {e: i for i, e in enumerate(entity_list)}
        n_ent = len(entity_list)

        # 特征矩阵：(n_ent, 2 * num_rels)
        # features[i, r_idx]           : 实体 i 作为头实体参与关系 r 的次数
        # features[i, num_rels + r_idx] : 实体 i 作为尾实体参与关系 r 的次数
        features = np.zeros((n_ent, 2 * num_rels), dtype=np.float32)

        for h, r, t in train_lines:
            r_idx = rel2idx[r]  # r always in rel2idx: train_lines ⊆ all_lines ⊆ self.relations
            h_idx = ent2idx.get(h)
            if h_idx is not None:
                features[h_idx, r_idx] += 1.0
            t_idx = ent2idx.get(t)
            if t_idx is not None:
                features[t_idx, num_rels + r_idx] += 1.0

        # L2 归一化（零向量保持为零，对应训练集中未出现的实体）
        features = normalize(features, norm='l2')

        # K-Means 聚类（大图用 MiniBatchKMeans 提速，小图用标准 KMeans 保精度）
        _LARGE_GRAPH_THRESHOLD = 10000  # 超过此实体数量时切换到 MiniBatchKMeans
        n_clusters = min(self.num_communities, n_ent)
        if n_ent > _LARGE_GRAPH_THRESHOLD:
            kmeans = MiniBatchKMeans(
                n_clusters=n_clusters, random_state=42,
                batch_size=2048, n_init=3, max_iter=300
            )
        else:
            kmeans = KMeans(
                n_clusters=n_clusters, random_state=42,
                n_init=10, max_iter=300
            )

        labels = kmeans.fit_predict(features)

        self.entity2comm = {entity_list[i]: int(labels[i]) for i in range(n_ent)}

        # 统计社区大小
        self.comm_sizes = defaultdict(int)
        for c in self.entity2comm.values():
            self.comm_sizes[c] += 1

    def _build_communities_degree_bucket(self, train_lines):
        """
        基于度数分桶 + 标签传播的结构性社区划分（旧方法，保留作为对比/后备）
        """
        # 计算每个实体的度数
        entity_degree = defaultdict(int)
        entity_neighbors = defaultdict(set)
        
        for h, r, t in train_lines:
            entity_degree[h] += 1
            entity_degree[t] += 1
            entity_neighbors[h].add(t)
            entity_neighbors[t].add(h)
        
        # 按度数排序实体
        sorted_entities = sorted(self.entities, key=lambda e: entity_degree.get(e, 0))
        
        # 初始分配：按度数均匀分桶
        bucket_size = max(1, len(sorted_entities) // self.num_communities)
        self.entity2comm = {}
        
        for i, e in enumerate(sorted_entities):
            comm = min(i // bucket_size, self.num_communities - 1)
            self.entity2comm[e] = comm
        
        # 迭代优化：让实体倾向于和邻居在同一社区（简单的标签传播）
        for iteration in range(3):  # 少量迭代即可
            new_comm = {}
            for e in self.entities:
                # 统计邻居的社区分布
                neighbor_comms = defaultdict(int)
                for neighbor in entity_neighbors.get(e, set()):
                    c = self.entity2comm.get(neighbor, 0)
                    neighbor_comms[c] += 1
                
                if neighbor_comms:
                    # 选择邻居最多的社区
                    best_comm = max(neighbor_comms.keys(), key=lambda c: neighbor_comms[c])
                    # 50% 概率采纳（保持多样性）
                    if neighbor_comms[best_comm] > len(entity_neighbors.get(e, set())) * 0.3:
                        new_comm[e] = best_comm
                    else:
                        new_comm[e] = self.entity2comm[e]
                else:
                    new_comm[e] = self.entity2comm[e]
            
            self.entity2comm = new_comm
        
        # 统计社区大小
        self.comm_sizes = defaultdict(int)
        for e, c in self.entity2comm.items():
            self.comm_sizes[c] += 1

    def _build_transition_matrices(self, all_lines):
        """
        为每个关系构建社区转移矩阵 P_r[u,v]
        带 Laplace 平滑
        """
        self.Pr = {}
        self.rel_count = defaultdict(int)
        
        # 初始化计数矩阵
        for r in self.relations:
            self.Pr[r] = torch.zeros(self.num_communities, self.num_communities, 
                                     dtype=torch.float32)
        
        # 统计转移
        for h, r, t in all_lines:
            u = self.entity2comm.get(h, 0)
            v = self.entity2comm.get(t, 0)
            self.Pr[r][u, v] += 1.0
            self.rel_count[r] += 1
        
        # Laplace 平滑 + 行归一化
        for r in self.relations:
            mat = self.Pr[r]
            # 加平滑
            mat = mat + self.alpha_smooth
            # 行归一化
            row_sum = mat.sum(dim=1, keepdim=True)
            self.Pr[r] = (mat / row_sum).to(self.device)

    def _build_global_matrix(self, all_lines):
        """
        构建全局转移矩阵，用于长尾关系回退
        """
        self.P_global = torch.zeros(self.num_communities, self.num_communities,
                                    dtype=torch.float32)
        
        for h, r, t in all_lines:
            u = self.entity2comm.get(h, 0)
            v = self.entity2comm.get(t, 0)
            self.P_global[u, v] += 1.0
        
        # Laplace 平滑 + 行归一化
        self.P_global = self.P_global + self.alpha_smooth
        row_sum = self.P_global.sum(dim=1, keepdim=True)
        self.P_global = (self.P_global / row_sum).to(self.device)

    def _get_transition_prob(self, r, u, v):
        """
        获取转移概率，长尾关系回退到全局
        """
        if r not in self.Pr or self.rel_count.get(r, 0) < self.min_rel_count:
            # 回退到全局矩阵
            return self.P_global[u, v]
        return self.Pr[r][u, v]

    def score_batch(self, triples):
        """
        计算批次中每个三元组的社区异常分数
        
        异常分 = 1 - P_r[u,v]
        概率越低 -> 异常分越高 -> 越可能是跨社区异常
        
        Returns:
            torch.Tensor: shape (batch_size,), 分数越高表示越可能是异常
        """
        vals = []
        
        for h, r, t in triples:
            u = self.entity2comm.get(h, 0)
            v = self.entity2comm.get(t, 0)
            
            # 获取转移概率（带回退）
            p = self._get_transition_prob(r, u, v)
            
            # 异常分 = 1 - 概率
            anomaly = torch.clamp(1.0 - p, 0.0, 1.0)
            vals.append(anomaly)
        
        return torch.stack(vals).to(self.device)
    
    def get_community_info(self, h, r, t):
        """
        返回三元组的社区信息（用于可解释性）
        """
        u = self.entity2comm.get(h, 0)
        v = self.entity2comm.get(t, 0)
        p = self._get_transition_prob(r, u, v)
        
        return {
            'head_community': u,
            'tail_community': v,
            'transition_prob': float(p),
            'anomaly_score': float(1.0 - p),
            'relation_count': self.rel_count.get(r, 0),
            'is_fallback': self.rel_count.get(r, 0) < self.min_rel_count
        }


# 向后兼容的别名
CommunityScorer = EnhancedCommunityScorer
