"""
可学习逻辑异常检测模块 (Learnable Logic Scorer v2)

核心思想：
- 关系作为"逻辑算子"而非"向量"来建模
- 统计特征 + BERT语义嵌入 → MLP → 软逻辑属性概率
- 检测：反对称违规、循环违规、传递性违规、功能性违规（新增）
- 输出连续值异常分数，与主模型自适应融合

v2 改进总览：
1. RelationLogicProfiler 输出结构优化：
   - 对称/反对称 互斥 → softmax（两者语义上不能同时成立）
   - 传递/不可循环/功能性 独立 → sigmoid
   - 新增第 5 个逻辑属性：P(功能性)（1对1关系约束）
2. 统计特征升级为 7 维：
   - 修复特征重复：特征 2（短环比例）改为跨关系短环（t→h via any relation），
     与特征 1（同关系反向边）区分，消除冗余维度
   - 统计特征仅使用 train 数据（避免异常样本污染，防止数据泄露）
   - 新增功能性比例特征（1 / 平均每头实体的尾实体数）
3. 传递性违规：无中间链时返回 1.0（原固定 0.5），梯度信号更清晰
4. 新增功能性违规检测：1对1关系中头实体有多尾实体为违规
5. 决策偏置 score_bias 改为可学习参数（原硬编码 0.3）
6. 融合权重扩展为 4 维（对应 4 类违规）
7. 图索引仍使用全量数据（保证违规检测能看到完整图结构）
8. 伪标签 / 自监督损失同步更新为 5 维
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
from transformers import AutoModel, AutoTokenizer, BertModel, BertTokenizer


class RelationLogicProfiler(nn.Module):
    """
    关系逻辑属性建模器 (v2)

    输出 5 个逻辑属性：
    - [0] P(对称)     }  softmax 互斥：一个关系不能同时是对称和反对称
    - [1] P(反对称)   }
    - [2] P(传递)       independent sigmoid
    - [3] P(不可循环)   independent sigmoid
    - [4] P(功能性)     independent sigmoid  <- 新增：1对1关系约束

    改进：原始版本四个属性全用独立 Sigmoid，导致 P(对称) 和 P(反对称) 可以同时为高，
    语义矛盾。现改为对称/反对称共享 softmax 分支互斥建模。
    """

    def __init__(self, bert_hidden_size: int = 768, stat_feature_dim: int = 7,
                 hidden_dim: int = 128):
        super().__init__()

        input_dim = bert_hidden_size + stat_feature_dim

        # 共享特征提取 trunk
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
        )

        # 分支 1：对称 vs 反对称（互斥，softmax 保证和为 1）
        self.sym_anti_head = nn.Linear(hidden_dim // 2, 2)

        # 分支 2：传递、不可循环、功能性（独立，各自 sigmoid）
        self.independent_head = nn.Linear(hidden_dim // 2, 3)

    def forward(self, bert_emb: torch.Tensor, stat_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            bert_emb:      (num_relations, bert_hidden_size)
            stat_features: (num_relations, stat_feature_dim)
        Returns:
            logic_probs:   (num_relations, 5)
                           [P(对称), P(反对称), P(传递), P(不可循环), P(功能性)]
        """
        x = torch.cat([bert_emb, stat_features], dim=-1)
        feat = self.trunk(x)
        sym_anti    = F.softmax(self.sym_anti_head(feat), dim=-1)   # (n, 2)，和为 1
        independent = torch.sigmoid(self.independent_head(feat))    # (n, 3)，各自独立
        return torch.cat([sym_anti, independent], dim=-1)           # (n, 5)


class LearnableLogicScorer(nn.Module):
    """
    可学习的逻辑异常评分器
    
    架构：
    1. RelationLogicProfiler: 预测每个关系的软逻辑属性
    2. 结构违规检测器: 基于图结构检测违规
    3. 异常分数计算: 加权组合各类违规分数
    """
    
    def __init__(self, lines: Dict[str, List],
                 relation_info: Dict[str, Dict],
                 bert_path: str,
                 device: str = "cpu",
                 temperature: float = 2.0,
                 freeze_bert: bool = True,
                 text_backend: str = "bert",
                 text_model_path: Optional[str] = None):
        """
        Args:
            lines:         {'train': [...], 'dev': [...], ...} 三元组数据
            relation_info: 关系信息字典 {relation_id: {'name': ..., ...}}
            bert_path:     BERT 模型路径
            device:        计算设备
            temperature:   sigmoid 温度参数
            freeze_bert:   是否冻结 BERT 参数
        """
        super().__init__()

        self.device = device
        self.temperature = temperature
        self.text_backend = text_backend.lower()
        self.text_model_path = text_model_path or bert_path
        self.freeze_text_encoder = freeze_bert

        # 数据分离：图索引使用全量；统计特征仅用 train（防止异常数据污染）
        all_lines = []
        for k in ["train", "dev", "test", "anomaly"]:
            if k in lines:
                all_lines.extend(lines[k])
        train_lines = lines.get("train", all_lines)

        # 构建图索引（全量）
        self._build_graph_index(all_lines)

        # 关系映射
        self.relations = list(relation_info.keys())
        self.rel2idx = {r: i for i, r in enumerate(self.relations)}
        self.num_relations = len(self.relations)

        # 统计特征（仅 train，7 维）
        self.stat_features = self._compute_stat_features(train_lines)

        # 文本编码器（BERT / BGE）
        self._init_text_encoder(relation_info)

        # 逻辑属性预测器（5 属性，7 维统计特征）
        self.logic_profiler = RelationLogicProfiler(
            bert_hidden_size=self.bert_hidden_size,
            stat_feature_dim=self.stat_features.shape[1],  # 7
            hidden_dim=128,
        )

        # 缓存
        self._cached_logic_probs = None
        self._cache_valid = False

        # 可学习参数
        # 4 类违规融合权重（反对称、循环、传递、功能性）
        self.fusion_weights = nn.Parameter(torch.tensor([0.3, 0.25, 0.2, 0.25]))
        # 决策偏置（原硬编码 0.3，改为可学习）
        self.score_bias = nn.Parameter(torch.tensor(0.3))

        print(f"[LearnableLogicScorer] v2 init: {len(all_lines)} triples "
              f"(train={len(train_lines)}), {self.num_relations} relations")
    
    def _build_graph_index(self, all_lines: List[Tuple]):
        """构建图索引（全量数据），仅保留关系分组索引用于精确违规检测"""
        self.triple_set = set(all_lines)

        # 按关系分组的出边: (h, r) -> {t1, t2, ...}
        self.rel_out_edges = defaultdict(set)
        for h, r, t in all_lines:
            self.rel_out_edges[(h, r)].add(t)

        # 按关系分组的入边: (t, r) -> {h1, h2, ...}
        self.rel_in_edges = defaultdict(set)
        for h, r, t in all_lines:
            self.rel_in_edges[(t, r)].add(h)
    
    def _compute_stat_features(self, train_lines: List[Tuple]) -> torch.Tensor:
        """
        计算每个关系的统计特征（7 维，仅使用 train 数据）。

        维度说明：
        0. 关系出现次数（log 归一化）
        1. 同关系反向边比例     -> 对称性指标（(h,r,t) 且 (t,r,h) 同时存在）
        2. 跨关系短环比例       -> 循环性指标（(h,r,t) 且 t→h 经由任意关系）
        3. 传递性链比例         -> 传递性指标
        4. 头实体多样性         -> unique_heads / count
        5. 尾实体多样性         -> unique_tails / count
        6. 功能性比例           -> 1 / 平均每头的尾实体数  [新增]
        """
        rel_count         = defaultdict(int)
        rel_reverse_count = defaultdict(int)
        rel_cycle_count   = defaultdict(int)
        rel_trans_count   = defaultdict(int)
        rel_heads         = defaultdict(set)
        rel_tails         = defaultdict(set)
        # 每个 (h, r) 对应的尾实体集合，用于功能性计算
        rel_head_fan_out  = defaultdict(lambda: defaultdict(set))

        train_triple_set = set(train_lines)
        # 跨关系出边集合：h -> {t1, t2, ...}（任意关系），用于跨关系短环检测
        train_out_any = defaultdict(set)
        for h, r, t in train_lines:
            train_out_any[h].add(t)

        for h, r, t in train_lines:
            rel_count[r] += 1
            rel_heads[r].add(h)
            rel_tails[r].add(t)
            rel_head_fan_out[r][h].add(t)

            # 特征 1：同关系反向边比例（对称性指标）
            # (h,r,t) 且 (t,r,h) 同时存在 → 同关系 2-环
            if (t, r, h) in train_triple_set:
                rel_reverse_count[r] += 1

            # 特征 2：跨关系短环比例（层级性指标）
            # (h,r,t) 且存在任意关系使得 t -> h → 一般短环
            # 与特征 1 区分：跨关系短环包含 h→t 且 t→h（但 t→h 可经由不同关系）
            if h in train_out_any.get(t, set()):
                rel_cycle_count[r] += 1

            # 传递性链：存在中间节点 m 使 r(h,m) 且 r(m,t)
            for m in self.rel_out_edges.get((h, r), set()):
                if t in self.rel_out_edges.get((m, r), set()):
                    rel_trans_count[r] += 1
                    break

        features  = []
        max_count = max(rel_count.values()) if rel_count else 1

        for r in self.relations:
            count = rel_count.get(r, 0)
            safe  = max(count, 1)

            # 功能性比例：1 / 平均每头的尾实体数
            # 每头 1 个尾 -> avg=1 -> func_ratio=1.0（高功能性）
            # 每头 5 个尾 -> avg=5 -> func_ratio=0.2（低功能性）
            fan_outs    = [len(v) for v in rel_head_fan_out[r].values()] if r in rel_head_fan_out else [1]
            avg_fan_out = sum(fan_outs) / max(len(fan_outs), 1)
            func_ratio  = 1.0 / max(avg_fan_out, 1.0)

            feat = [
                (torch.log1p(torch.tensor(float(count))) /
                 torch.log1p(torch.tensor(float(max_count)))).item(),  # 0. log 归一化频次
                rel_reverse_count.get(r, 0) / safe,                    # 1. 同关系反向边比例
                rel_cycle_count.get(r, 0)   / safe,                    # 2. 同关系短环比例
                rel_trans_count.get(r, 0)   / safe,                    # 3. 传递性链比例
                len(rel_heads.get(r, set())) / safe,                   # 4. 头实体多样性
                len(rel_tails.get(r, set())) / safe,                   # 5. 尾实体多样性
                func_ratio,                                             # 6. 功能性比例（新增）
            ]
            features.append(feat)

        return torch.tensor(features, dtype=torch.float32)
    
    def _init_text_encoder(self, relation_info: Dict):
        """初始化文本编码器并预计算关系嵌入（支持 BERT / BGE）。"""
        try:
            if self.text_backend == 'bge':
                print(f"[LearnableLogicScorer] Loading BGE encoder from {self.text_model_path}")
                self.text_tokenizer = AutoTokenizer.from_pretrained(self.text_model_path)
                self.text_model = AutoModel.from_pretrained(self.text_model_path)
                self.bert_hidden_size = self.text_model.config.hidden_size
                if self.freeze_text_encoder:
                    for param in self.text_model.parameters():
                        param.requires_grad = False
                    print("[LearnableLogicScorer] BGE parameters frozen")
                self._compute_relation_embeddings(relation_info)
                print(f"[LearnableLogicScorer] Text backend: bge (dim={self.bert_hidden_size})")
            else:
                print(f"[LearnableLogicScorer] Loading BERT from {self.text_model_path}")
                self.text_tokenizer = BertTokenizer.from_pretrained(self.text_model_path)
                self.text_model = BertModel.from_pretrained(self.text_model_path)
                self.bert_hidden_size = self.text_model.config.hidden_size
                if self.freeze_text_encoder:
                    for param in self.text_model.parameters():
                        param.requires_grad = False
                    print("[LearnableLogicScorer] BERT parameters frozen")
                self._compute_relation_embeddings(relation_info)
                print(f"[LearnableLogicScorer] Text backend: bert (dim={self.bert_hidden_size})")
        except Exception as e:
            print(f"[LearnableLogicScorer] Warning: Failed to load {self.text_backend} encoder ({e}), using random embeddings")
            self.text_model = None
            self.text_tokenizer = None
            self.bert_hidden_size = 768
            self.relation_embeddings = nn.Parameter(
                torch.randn(self.num_relations, self.bert_hidden_size) * 0.02
            )
    
    def _compute_relation_embeddings(self, relation_info: Dict):
        """使用文本编码器（BERT/BGE）计算关系名称的语义嵌入。"""
        rel_texts = []
        for r in self.relations:
            info = relation_info.get(r, {})
            # 获取关系名称，处理特殊格式
            name = info.get('name', r)
            if isinstance(name, str):
                # 清理关系名称（去除路径格式）
                clean_name = name.replace('/', ' ').replace('_', ' ').strip()
                if not clean_name:
                    clean_name = r.replace('/', ' ').replace('_', ' ').strip()
                rel_texts.append(clean_name)
            else:
                rel_texts.append(str(r))
        
        # 批量编码
        with torch.no_grad():
            embeddings = []
            batch_size = 32
            for i in range(0, len(rel_texts), batch_size):
                batch_texts = rel_texts[i:i+batch_size]
                inputs = self.text_tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=64,
                    return_tensors='pt'
                )
                outputs = self.text_model(**inputs)

                if self.text_backend == 'bge':
                    token_embeddings = outputs.last_hidden_state
                    attention_mask = inputs['attention_mask'].unsqueeze(-1).to(token_embeddings.dtype)
                    masked_embeddings = token_embeddings * attention_mask
                    sum_embeddings = masked_embeddings.sum(dim=1)
                    token_count = attention_mask.sum(dim=1).clamp(min=1e-8)
                    batch_emb = sum_embeddings / token_count
                    batch_emb = F.normalize(batch_emb, p=2, dim=-1)
                else:
                    # BERT 分支保持 CLS 池化
                    batch_emb = outputs.last_hidden_state[:, 0, :]
                embeddings.append(batch_emb)
            
            self.relation_embeddings = nn.Parameter(
                torch.cat(embeddings, dim=0),
                requires_grad=False  # BERT嵌入不参与训练
            )

        backend_name = "BGE" if self.text_backend == 'bge' else "BERT"
        print(f"[LearnableLogicScorer] Computed {backend_name} embeddings for {len(rel_texts)} relations")
    
    def _get_logic_probs(self, use_cache: bool = True) -> torch.Tensor:
        """
        获取所有关系的逻辑属性概率
        
        Args:
            use_cache: 是否使用缓存（训练时应设为False以保持梯度）
        
        Returns:
            (num_relations, 4) - [P(对称), P(反对称), P(传递), P(不可循环)]
        """
        # 训练模式下不使用缓存
        if self.training:
            use_cache = False
        
        if use_cache and self._cache_valid and self._cached_logic_probs is not None:
            return self._cached_logic_probs
        
        # 计算逻辑属性概率
        bert_emb = self.relation_embeddings.to(self.device)
        stat_feat = self.stat_features.to(self.device)
        
        logic_probs = self.logic_profiler(bert_emb, stat_feat)
        
        # 只在eval模式下缓存
        if not self.training:
            self._cached_logic_probs = logic_probs.detach()
            self._cache_valid = True
        
        return logic_probs
    
    def invalidate_cache(self):
        """使缓存失效（在参数更新后调用）"""
        self._cache_valid = False
    
    def _check_reverse_violation(self, h, r, t) -> float:
        """
        检查反对称违规
        如果关系应该是反对称的，但存在反向边 (t, r, h)，返回违规分数
        """
        if (t, r, h) in self.triple_set:
            return 1.0
        return 0.0
    
    def _check_cycle_violation(self, h, r, t, max_depth: int = 3) -> float:
        """
        检查循环违规（同关系 BFS）
        对于不可循环的关系，检测是否存在沿同一关系 r 的 t →* h 返回路径
        
        修复说明：只沿同一关系 r 的边进行 BFS，避免跨关系假阳性。
        例如 (A, locatedIn, B) 和 (B, hasCapital, A) 不应被判为 locatedIn 的循环违规。
        
        返回: 违规分数 (0-1)，路径越短分数越高
        """
        if h == t:
            return 0.8  # 自环
        
        # 检查同关系的直接反向边 (t, r, h)
        if h in self.rel_out_edges.get((t, r), set()):
            return 1.0
        
        # 同关系 BFS：仅沿关系 r 的边行走
        visited = {t}
        frontier = [t]
        
        for depth in range(max_depth):
            next_frontier = []
            for node in frontier:
                for neighbor in self.rel_out_edges.get((node, r), set()):
                    if neighbor == h:
                        # 找到同关系返回路径，深度越浅分数越高
                        return 1.0 / (depth + 2)
                    if neighbor not in visited:
                        visited.add(neighbor)
                        next_frontier.append(neighbor)
            frontier = next_frontier
            if not frontier:
                break
        
        return 0.0
    
    def _check_transitivity_violation(self, h, r, t) -> float:
        """
        传递性违规：对于传递关系 r，(h,r,t) 存在但缺少传递链支撑 h->m->t。

        逻辑：若 r 是传递的，则 r(h,t) 应能由链 r(h,m)^r(m,t) 推导。
        无法推导（无中间节点）说明这条边可能是无传递依据的伪造直接边。

        修正：原固定返回 0.5（常数，梯度全为 0）-> 改为 1.0，
        使 p_trans * 1.0 能为 logic_profiler 提供有效梯度。
        """
        h_out  = self.rel_out_edges.get((h, r), set())
        t_in   = self.rel_in_edges.get((t, r), set())
        common = h_out & t_in
        return 0.0 if common else 1.0

    def _check_functional_violation(self, h, r, t) -> float:
        """
        功能性违规（新增）：函数性（1对1/1对N）关系要求每个头实体至多对应一个尾实体。
        若同一头实体 h 在关系 r 下对应多个尾实体，视为违规。

        应用场景：bornIn、capitalOf、hasSpouse 等严格 1对1 关系中，
        多个尾实体说明至少有一个是错误三元组。

        违规分数随多余尾实体数增加，soft 处理，上限 1.0。
        """
        tails = self.rel_out_edges.get((h, r), set())
        n = len(tails)
        if n <= 1:
            return 0.0
        return min(1.0, (n - 1) / 5.0)
    
    def score_batch(self, triples: List[Tuple]) -> torch.Tensor:
        """
        计算批次中每个三元组的逻辑异常分数。

        流程：4 类违规检测 -> 乘以对应逻辑属性概率 -> 可学习权重融合 -> sigmoid 映射

        Returns:
            (batch_size,)  分数越高越可能是逻辑异常三元组
        """
        logic_probs = self._get_logic_probs()            # (num_relations, 5)
        weights     = F.softmax(self.fusion_weights, dim=0)  # (4,)，和为 1

        rel_indices = []
        rev_viol    = []
        cycle_viol  = []
        trans_viol  = []
        func_viol   = []

        for h, r, t in triples:
            rel_indices.append(self.rel2idx.get(r, 0))  # 未知关系 fallback 到 0
            rev_viol.append(self._check_reverse_violation(h, r, t))
            cycle_viol.append(self._check_cycle_violation(h, r, t))
            trans_viol.append(self._check_transitivity_violation(h, r, t))
            func_viol.append(self._check_functional_violation(h, r, t))

        rel_indices = torch.tensor(rel_indices, dtype=torch.long,    device=self.device)
        rev_viol    = torch.tensor(rev_viol,    dtype=torch.float32, device=self.device)
        cycle_viol  = torch.tensor(cycle_viol,  dtype=torch.float32, device=self.device)
        trans_viol  = torch.tensor(trans_viol,  dtype=torch.float32, device=self.device)
        func_viol   = torch.tensor(func_viol,   dtype=torch.float32, device=self.device)

        batch_probs = logic_probs[rel_indices]   # (batch, 5)
        # p_sym    = batch_probs[:, 0]  # 对称（已与反对称互斥，不直接构成违规）
        p_anti    = batch_probs[:, 1]   # 反对称
        p_trans   = batch_probs[:, 2]   # 传递
        p_acyclic = batch_probs[:, 3]   # 不可循环
        p_func    = batch_probs[:, 4]   # 功能性

        # 违规分 × 对应逻辑属性概率（梯度可流回 logic_profiler MLP）
        anti_scores  = p_anti    * rev_viol
        cycle_scores = p_acyclic * cycle_viol
        trans_scores = p_trans   * trans_viol
        func_scores  = p_func    * func_viol

        # 4 类违规加权融合
        raw_scores = (weights[0] * anti_scores  +
                      weights[1] * cycle_scores +
                      weights[2] * trans_scores +
                      weights[3] * func_scores)

        # 温度调节 sigmoid，偏置 score_bias 可学习（原硬编码 0.3）
        final_scores = torch.sigmoid(self.temperature * (raw_scores - self.score_bias))

        return final_scores
    
    def get_relation_logic_profile(self, r) -> Dict:
        """获取指定关系的逻辑属性概况（用于可解释性分析）"""
        r_idx = self.rel2idx.get(r, -1)
        if r_idx < 0:
            return {"error": "unknown relation"}

        logic_probs = self._get_logic_probs()
        probs = logic_probs[r_idx]

        return {
            "relation":         r,
            "P(symmetric)":     probs[0].item(),
            "P(antisymmetric)": probs[1].item(),
            "P(transitive)":    probs[2].item(),
            "P(acyclic)":       probs[3].item(),
            "P(functional)":    probs[4].item(),
            "stat_features":    self.stat_features[r_idx].tolist(),
            "stat_keys": ["log_freq", "reverse_ratio", "cycle_ratio",
                          "trans_ratio", "head_div", "tail_div", "func_ratio"],
        }
    
    def get_anomaly_reason(self, h, r, t) -> List[str]:
        """返回三元组异常原因（用于可解释性分析）"""
        r_idx = self.rel2idx.get(r, -1)
        if r_idx < 0:
            return ["unknown_relation"]

        logic_probs = self._get_logic_probs()
        probs     = logic_probs[r_idx]
        p_anti    = probs[1].item()
        p_trans   = probs[2].item()
        p_acyclic = probs[3].item()
        p_func    = probs[4].item()

        reasons = []

        rev = self._check_reverse_violation(h, r, t)
        if rev > 0 and p_anti > 0.5:
            reasons.append(f"antisymmetric_violation (P_anti={p_anti:.2f})")

        cycle = self._check_cycle_violation(h, r, t)
        if cycle > 0 and p_acyclic > 0.5:
            reasons.append(f"cycle_violation (score={cycle:.2f}, P_acyclic={p_acyclic:.2f})")

        trans = self._check_transitivity_violation(h, r, t)
        if trans > 0 and p_trans > 0.5:
            reasons.append(f"transitivity_gap (P_trans={p_trans:.2f})")

        func = self._check_functional_violation(h, r, t)
        if func > 0 and p_func > 0.5:
            tails = self.rel_out_edges.get((h, r), set())
            reasons.append(f"functional_violation (n_tails={len(tails)}, P_func={p_func:.2f})")

        return reasons if reasons else ["no_logic_violation"]
    
    def _compute_pseudo_labels(self) -> torch.Tensor:
        """
        基于统计特征生成 5 维伪标签，为 MLP 提供弱自监督训练信号。

        映射原理：
        - P(对称)     <- 同关系反向边比例（feat[1]）
        - P(反对称)   <- 1 - 反向边比例
        - P(传递)     <- 传递链比例（feat[3]）
        - P(不可循环) <- 1 - 跨关系短环比例（feat[2]，跨关系短环包含同关系反向边，
                         因此 1 - feat[2] ≤ 1 - feat[1]，对不可循环更严格）
        - P(功能性)   <- 功能性比例（feat[6]，新增维度）

        Returns:
            (num_relations, 5) 伪标签，值域 [0, 1]
        """
        feat          = self.stat_features          # (num_relations, 7)
        reverse_ratio = feat[:, 1]                  # 对称性代理（同关系反向边）
        cycle_ratio   = feat[:, 2]                  # 跨关系短环（feat[2] >= feat[1]）
        trans_ratio   = feat[:, 3]                  # 传递性比例
        func_ratio    = feat[:, 6]                  # 功能性比例（新增）

        pseudo = torch.zeros(self.num_relations, 5)
        pseudo[:, 0] = reverse_ratio                           # P(对称)
        pseudo[:, 1] = (1.0 - reverse_ratio).clamp(0.0, 1.0)  # P(反对称)
        pseudo[:, 2] = trans_ratio                              # P(传递)
        pseudo[:, 3] = (1.0 - cycle_ratio).clamp(0.0, 1.0)    # P(不可循环)：用跨关系短环更保守
        pseudo[:, 4] = func_ratio                               # P(功能性)
        return pseudo.clamp(0.0, 1.0)
    
    def get_supervision_loss(self) -> torch.Tensor:
        """
        计算 MLP 逻辑属性预测器的自监督损失。
        
        用统计特征衍生的伪标签监督 MLP 输出，提供直接训练信号。
        该损失应在主训练循环中以较小权重（如 0.05）加入总损失。
        
        Returns:
            标量损失 tensor（保持梯度）
        """
        pseudo_labels = self._compute_pseudo_labels().to(self.device)
        predicted = self._get_logic_probs(use_cache=False)  # 不使用缓存，保持梯度
        return F.binary_cross_entropy(predicted, pseudo_labels)
    
    def forward(self, triples: List[Tuple]) -> torch.Tensor:
        """前向传播，用于端到端训练"""
        return self.score_batch(triples)
    
    def get_parameters(self):
        """获取可训练参数列表"""
        params = list(self.logic_profiler.parameters())
        params.append(self.fusion_weights)
        params.append(self.score_bias)
        if hasattr(self, 'relation_embeddings') and self.relation_embeddings.requires_grad:
            params.append(self.relation_embeddings)
        return params


# 保持向后兼容的别名
LogicScorer = LearnableLogicScorer
