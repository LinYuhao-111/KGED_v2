"""
增强版社区异常检测器
- 基于图结构的社区划分（使用实体度数 + 邻居相似性聚类）
- 模块矩阵 + Laplace 平滑
- 长尾关系回退到全局
- 支持后续扩展为 BERT 语义社区
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import defaultdict
from scipy import sparse


class CommunityModularityMatrix:
    """计算知识图谱的模块度矩阵 B"""
    
    def __init__(self, triples, num_entities):
        """
        Args:
            triples: [(h, r, t), ...] 三元组列表
            num_entities: 实体总数
        """
        self.num_entities = num_entities
        self.entity2idx = {}  # 实体名 -> 索引
        self.idx2entity = {}  # 索引 -> 实体名
        
        # 构建实体索引
        entities = set()
        for h, r, t in triples:
            entities.add(h)
            entities.add(t)
        
        for idx, e in enumerate(sorted(entities)):
            self.entity2idx[e] = idx
            self.idx2entity[idx] = e
        
        self.actual_num = len(entities)
        
        # 计算邻接矩阵 A 和度（使用稀疏矩阵）
        self.A = self._build_adjacency_matrix(triples)
        self.degree = np.array(self.A.sum(axis=1)).flatten()  # 从稀疏矩阵计算度
        self.total_edges = self.A.sum() / 2  # 无向图
        
        # 不构建完整的 B 矩阵，而是按需计算
        # 这样可以节省大量内存
        print(f"[CommunityModularityMatrix] Using sparse matrix (nnz={self.A.nnz}, density={self.A.nnz/(self.actual_num**2)*100:.4f}%)")
    
    def _build_adjacency_matrix(self, triples):
        """构建邻接矩阵（稀疏矩阵，无向图）"""
        # 使用 lil_matrix 构建（适合逐步添加元素）
        A = sparse.lil_matrix((self.actual_num, self.actual_num), dtype=np.float32)
        
        for h, r, t in triples:
            if h in self.entity2idx and t in self.entity2idx:
                i = self.entity2idx[h]
                j = self.entity2idx[t]
                A[i, j] = 1
                A[j, i] = 1  # 对称
        
        # 转换为 csr 格式（适合计算）
        return A.tocsr()
    
    def get_modularity_row(self, node_idx):
        """
        按需计算模块度矩阵的一行 B[i, :]
        Args:
            node_idx: 节点索引
        Returns:
            B[i, :] 作为 numpy array
        """
        # A[i, :] - (k_i * k) / (2m)
        A_row = self.A[node_idx, :].toarray().flatten()
        k_i = self.degree[node_idx]
        E_row = (k_i * self.degree) / (2 * self.total_edges + 1e-10)
        B_row = A_row - E_row
        return B_row.astype(np.float32)


class CommunityAutoEncoder(nn.Module):
    """
    社区检测 AutoEncoder
    输入：模块度矩阵 B 的每一行（每个节点的社区特征）
    输出：社区特定表示 z_a + 重构的 B
    """
    
    def __init__(self, num_nodes, hidden_dims=[256, 128, 64], latent_dim=32):
        """
        Args:
            num_nodes: 节点数量
            hidden_dims: 编码器隐藏层维度
            latent_dim: 社区潜表示维度
        """
        super().__init__()
        self.num_nodes = num_nodes
        self.latent_dim = latent_dim
        
        # 编码器：B (num_nodes,) -> z_a (latent_dim,)
        encoder_layers = []
        input_dim = num_nodes
        for hidden_dim in hidden_dims:
            encoder_layers.append(nn.Linear(input_dim, hidden_dim))
            encoder_layers.append(nn.ReLU())
            encoder_layers.append(nn.Dropout(0.1))
            input_dim = hidden_dim
        encoder_layers.append(nn.Linear(input_dim, latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)
        
        # 解码器：z_a (latent_dim,) -> B_recon (num_nodes,)
        decoder_layers = []
        input_dim = latent_dim
        for hidden_dim in reversed(hidden_dims):
            decoder_layers.append(nn.Linear(input_dim, hidden_dim))
            decoder_layers.append(nn.ReLU())
            decoder_layers.append(nn.Dropout(0.1))
            input_dim = hidden_dim
        decoder_layers.append(nn.Linear(input_dim, num_nodes))
        decoder_layers.append(nn.Tanh())  # B 的值域在 [-1, 1] 附近
        self.decoder = nn.Sequential(*decoder_layers)
    
    def forward(self, B):
        """
        Args:
            B: (batch_size, num_nodes) 模块度矩阵的行
        Returns:
            z_a: (batch_size, latent_dim) 社区表示
            B_recon: (batch_size, num_nodes) 重构的 B
        """
        z_a = self.encoder(B)
        B_recon = self.decoder(z_a)
        return z_a, B_recon
    
    def get_community_embedding(self, B):
        """只返回社区表示"""
        with torch.no_grad():
            z_a = self.encoder(B)
        return z_a
    
    def reconstruction_loss(self, B, B_recon):
        """计算重构损失"""
        return F.mse_loss(B_recon, B)


class LearnableCommunityModule(nn.Module):
    """
    可学习的社区感知模块（整合版）
    - 初始化时构建模块度矩阵 B
    - 训练 AutoEncoder 学习社区表示
    - 提供社区异常分数
    - 提供社区表示用于融合
    """
    
    def __init__(self, triples, entity2idx, hidden_dims=[256, 128, 64], 
                 latent_dim=32, device='cpu'):
        """
        Args:
            triples: {'train': [...], 'dev': [...], ...}
            entity2idx: {entity_name: idx} 实体到索引的映射
            hidden_dims: AE 隐藏层维度
            latent_dim: 社区潜表示维度
            device: 计算设备
        """
        super().__init__()
        self.device = device
        self.entity2idx = entity2idx
        self.num_entities = len(entity2idx)
        
        # 收集所有三元组
        all_triples = []
        for k in ["train", "dev", "test"]:
            if k in triples:
                all_triples.extend(triples[k])
        
        print(f"[LearnableCommunityModule] Building modularity matrix for {len(all_triples)} triples...")
        # 现在使用稀疏矩阵
        self.mod_matrix = CommunityModularityMatrix(all_triples, self.num_entities)
        actual_num = self.mod_matrix.actual_num
        
        print(f"[LearnableCommunityModule] Actual entities: {actual_num}")
        
        # 不预先构建完整的 B 矩阵，而是按需采样构建训练数据
        # 这样可以避免内存溢出
        
        # 构建 AutoEncoder
        self.community_ae = CommunityAutoEncoder(
            num_nodes=actual_num,
            hidden_dims=hidden_dims,
            latent_dim=latent_dim
        ).to(device)
        
        # 社区表示缓存
        self.community_embeddings = None
        self._update_community_embeddings()
        
        print(f"[LearnableCommunityModule] Initialized with latent_dim={latent_dim}")
    
    def _update_community_embeddings(self):
        # 由于内存限制，分批处理
        batch_size = 256
        num_nodes = self.mod_matrix.actual_num
        
        embeddings = []
        with torch.no_grad():
            for start_idx in range(0, num_nodes, batch_size):
                end_idx = min(start_idx + batch_size, num_nodes)
                
                # 获取这批节点的 B 行
                B_batch = []
                for i in range(start_idx, end_idx):
                    B_row = self.mod_matrix.get_modularity_row(i)
                    B_batch.append(B_row)
                
                B_batch = torch.FloatTensor(np.array(B_batch)).to(self.device)
                z_a, _ = self.community_ae(B_batch)
                embeddings.append(z_a.cpu())
            
            self.community_embeddings = torch.cat(embeddings, dim=0).to(self.device)
    
    def get_entity_community_embedding(self, entity_names):
        """
        获取指定实体的社区表示
        Args:
            entity_names: [entity1, entity2, ...] 实体名列表
        Returns:
            (len(entity_names), latent_dim) 社区表示
        """
        indices = []
        for e in entity_names:
            if e in self.mod_matrix.entity2idx:
                indices.append(self.mod_matrix.entity2idx[e])
            else:
                # 未见过的实体用零向量
                indices.append(-1)
        
        embeddings = []
        for idx in indices:
            if idx >= 0:
                embeddings.append(self.community_embeddings[idx])
            else:
                embeddings.append(torch.zeros(self.community_ae.latent_dim).to(self.device))
        
        return torch.stack(embeddings)
    
    def forward_batch(self, triples):
        """
        前向传播（训练模式）
        Args:
            triples: [(h, r, t), ...] 三元组列表
        Returns:
            z_a_batch: (batch_size, latent_dim) 每个三元组的社区表示
            B_recon: (batch_size * 2, num_nodes) 重构的 B（头尾实体）
            B_target: (batch_size * 2, num_nodes) 目标 B
        """
        batch_size = len(triples)
        
        # 提取头尾实体的 B 行
        B_rows = []
        indices = []
        
        for h, r, t in triples:
            h_idx = self.mod_matrix.entity2idx.get(h, -1)
            t_idx = self.mod_matrix.entity2idx.get(t, -1)
            
            if h_idx >= 0:
                B_row = self.mod_matrix.get_modularity_row(h_idx)
                B_rows.append(B_row)
                indices.append(('h', h_idx))
            if t_idx >= 0:
                B_row = self.mod_matrix.get_modularity_row(t_idx)
                B_rows.append(B_row)
                indices.append(('t', t_idx))
        
        if not B_rows:
            # 无有效实体
            return None, None, None
        
        B_batch = torch.FloatTensor(np.array(B_rows)).to(self.device)
        
        # 通过 AE
        z_a, B_recon = self.community_ae(B_batch)
        
        # 重组为 (batch_size, latent_dim)：取头尾的平均
        z_a_batch = []
        idx = 0
        for h, r, t in triples:
            h_idx = self.mod_matrix.entity2idx.get(h, -1)
            t_idx = self.mod_matrix.entity2idx.get(t, -1)
            
            embeddings = []
            if h_idx >= 0:
                embeddings.append(z_a[idx])
                idx += 1
            if t_idx >= 0:
                embeddings.append(z_a[idx])
                idx += 1
            
            if embeddings:
                z_a_batch.append(torch.stack(embeddings).mean(dim=0))
            else:
                z_a_batch.append(torch.zeros(self.community_ae.latent_dim).to(self.device))
        
        z_a_batch = torch.stack(z_a_batch)
        
        return z_a_batch, B_recon, B_batch
    
    def compute_anomaly_scores(self, triples):
        """
        计算社区异常分数（基于重构误差）
        Args:
            triples: [(h, r, t), ...] 三元组列表
        Returns:
            (batch_size,) 异常分数，越高越可能是异常
        """
        # 使用 no_grad 避免在推理时计算梯度
        with torch.no_grad():
            _, B_recon, B_target = self.forward_batch(triples)
        
        if B_recon is None:
            # 无有效实体，返回零分
            return torch.zeros(len(triples)).to(self.device)
        
        # 计算每行的重构误差（使用 MSE 而非 L2 norm，更稳定）
        recon_errors = torch.mean((B_recon - B_target) ** 2, dim=1)
        
        # 使用 sigmoid 归一化到 [0, 1]，避免极端值
        # 先标准化，再 sigmoid
        if recon_errors.std() > 1e-6:
            recon_errors_norm = (recon_errors - recon_errors.mean()) / (recon_errors.std() + 1e-10)
            recon_errors = torch.sigmoid(recon_errors_norm)
        else:
            # 方差太小，直接归一化
            if recon_errors.max() > 0:
                recon_errors = recon_errors / (recon_errors.max() + 1e-10)
        
        # 重组为 (batch_size,)：取头尾的最大值（更敏感地检测异常）
        scores = []
        idx = 0
        for h, r, t in triples:
            h_idx = self.mod_matrix.entity2idx.get(h, -1)
            t_idx = self.mod_matrix.entity2idx.get(t, -1)
            
            errors = []
            if h_idx >= 0:
                errors.append(recon_errors[idx])
                idx += 1
            if t_idx >= 0:
                errors.append(recon_errors[idx])
                idx += 1
            
            if errors:
                # 使用 max 而非 mean，对异常更敏感
                scores.append(torch.stack(errors).max())
            else:
                scores.append(torch.tensor(0.0).to(self.device))
        
        return torch.stack(scores)
    
    def get_reconstruction_loss(self, triples):
        """
        获取社区重构损失（用于多任务训练）
        Args:
            triples: [(h, r, t), ...] 三元组列表
        Returns:
            scalar loss
        """
        _, B_recon, B_target = self.forward_batch(triples)
        
        if B_recon is None:
            return torch.tensor(0.0).to(self.device)
        
        return self.community_ae.reconstruction_loss(B_target, B_recon)
    
    def update_embeddings(self):
        """训练后更新社区表示缓存"""
        self._update_community_embeddings()


class CommunityGateway(nn.Module):
    """
    社区门控融合模块（受 ComGA gateway 启发）
    将社区表示融合进主模型的隐藏层
    """
    
    def __init__(self, main_dim, community_dim):
        """
        Args:
            main_dim: 主模型的隐藏层维度
            community_dim: 社区表示维度
        """
        super().__init__()
        
        # 将社区表示投影到主模型维度
        self.community_proj = nn.Linear(community_dim, main_dim)
        
        # 门控机制：学习融合权重
        self.gate = nn.Sequential(
            nn.Linear(main_dim + community_dim, main_dim),
            nn.Sigmoid()
        )
    
    def forward(self, main_features, community_features):
        """
        Args:
            main_features: (batch_size, main_dim) 主模型特征
            community_features: (batch_size, community_dim) 社区特征
        Returns:
            fused_features: (batch_size, main_dim) 融合后的特征
        """
        # 投影社区特征
        community_proj = self.community_proj(community_features)
        
        # 计算门控权重
        gate_input = torch.cat([main_features, community_features], dim=-1)
        gate_weight = self.gate(gate_input)
        
        # 融合：加权组合
        fused_features = gate_weight * main_features + (1 - gate_weight) * community_proj
        
        return fused_features
