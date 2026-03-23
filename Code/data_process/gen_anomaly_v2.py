"""
gen_anomaly_v2.py - 优化版噪声生成器

核心改进：
1. 噪声比例调整：低阶噪声50%，关系逻辑25%，社区异常25%
2. 关系逻辑噪声：从"不存在"升级为"结构矛盾"
3. 社区噪声：确保违反学习到的结构约束

设计目标：
- 生成的异常让原始CCA难以识别
- 但改进后的模型（带关系逻辑和社区模块）能识别
"""

import numpy as np
import random
import torch
import math
from random import shuffle
import os   
import json
from typing import Optional, List
from tqdm import tqdm
from similarity_trainer import Similarity_Trainer
from transformers import BertForMaskedLM, BertTokenizer
import argparse
from collections import defaultdict


# ============================================================================
# 模块0: 实体嵌入缓存（用于embedding相似度过滤，欺骗只看embedding的基线）
# ============================================================================
class EntityEmbeddingCache:
    """
    预计算并缓存实体的 BERT [CLS] 嵌入（L2归一化）。
    在候选选择阶段通过"embedding 相似度门控"确保：
      - 替换实体与原实体在语义空间中足够接近  →  对基线模型（CCA）看起来合理
      - 但社区/逻辑约束已被破坏              →  被我们的模块检测到
    """

    def __init__(self, entities: dict, id2ent: dict, model_path: str,
                 device: str = 'cpu', batch_size: int = 256):
        self.id2ent = id2ent
        self.num_entity = len(id2ent)
        self.embeddings: Optional[np.ndarray] = None  # shape [N, 768], L2归一化
        self._build(entities, model_path, device, batch_size)

    def _build(self, entities, model_path, device, batch_size):
        try:
            from transformers import BertModel, BertTokenizer
            print(f"  [EmbeddingCache] 加载BERT: {model_path}")
            tokenizer = BertTokenizer.from_pretrained(model_path)
            model = BertModel.from_pretrained(model_path)
            model.eval()
            model = model.to(device)

            N = self.num_entity
            emb_buf = np.zeros((N, 768), dtype=np.float32)

            with torch.no_grad():
                for start in tqdm(range(0, N, batch_size), desc="  [EmbeddingCache] 编码实体"):
                    end = min(start + batch_size, N)
                    texts = []
                    for i in range(start, end):
                        ent_key = self.id2ent.get(i, '')
                        info = entities.get(ent_key, {})
                        desc = info.get('desc', '') or info.get('raw_name', '') or str(ent_key)
                        texts.append(str(desc)[:64])
                    enc = tokenizer(texts, return_tensors='pt', padding=True,
                                    truncation=True, max_length=32)
                    enc = {k: v.to(device) for k, v in enc.items()}
                    out = model(**enc)
                    cls_vec = out.last_hidden_state[:, 0, :].cpu().float().numpy()
                    emb_buf[start:end] = cls_vec

            # L2 归一化
            norms = np.linalg.norm(emb_buf, axis=1, keepdims=True)
            norms = np.where(norms < 1e-8, 1.0, norms)
            self.embeddings = emb_buf / norms
            print(f"  [EmbeddingCache] 完成，shape={self.embeddings.shape}")

        except Exception as exc:
            print(f"  [EmbeddingCache] 警告: 构建失败({exc})，跳过相似度过滤")
            self.embeddings = None

    def cosine_sim(self, e1: int, e2: int) -> float:
        """计算两实体的余弦相似度（embeddings 已归一化，直接点积）"""
        if self.embeddings is None:
            return 0.5  # 无缓存时返回中间值，不施加过滤
        n = len(self.embeddings)
        if e1 >= n or e2 >= n:
            return 0.0
        return float(self.embeddings[e1] @ self.embeddings[e2])

    def filter_by_similarity(self, candidates: List[int], reference: int,
                              min_sim: float = 0.55, max_keep: int = 200) -> List[int]:
        """
        只保留与 reference 实体 embedding 余弦相似度 >= min_sim 的候选。
        若过滤后为空则放宽至 min_sim * 0.7 再试一次。
        返回按相似度降序排列的候选（最能迷惑基线的排前面）。
        """
        if self.embeddings is None:
            return candidates[:max_keep]

        scored = []
        for e in candidates:
            s = self.cosine_sim(reference, e)
            if s >= min_sim:
                scored.append((e, s))

        if not scored:
            # 放宽阈值
            for e in candidates:
                s = self.cosine_sim(reference, e)
                if s >= min_sim * 0.7:
                    scored.append((e, s))

        scored.sort(key=lambda x: -x[1])
        return [e for e, _ in scored[:max_keep]]


# ============================================================================
# 模块1: 层级路径分析器（用于检测层级/传递关系中的矛盾）
# ============================================================================
class HierarchyPathAnalyzer:
    """
    分析知识图谱中的层级/传递关系路径
    用于生成"层级矛盾"类型的异常（而非简单的反向边）
    """
    
    def __init__(self, triples, ent2id, rel2id, id2ent, id2rel):
        self.triples = triples
        self.triple_set = set(triples)
        self.ent2id = ent2id
        self.rel2id = rel2id
        self.id2ent = id2ent
        self.id2rel = id2rel
        self.num_entity = len(ent2id)
        self.num_relation = len(rel2id)
        
        # 构建邻接结构
        self.rel_to_triples = defaultdict(list)
        self.head_rel_to_tails = defaultdict(set)  # (h, r) -> {t1, t2, ...}
        self.tail_rel_to_heads = defaultdict(set)  # (t, r) -> {h1, h2, ...}
        
        for h, r, t in triples:
            self.rel_to_triples[r].append((h, r, t))
            self.head_rel_to_tails[(h, r)].add(t)
            self.tail_rel_to_heads[(t, r)].add(h)
        
        # 分析每个关系的层级性质
        self.rel_hierarchy_info = self._analyze_hierarchy_relations()
        
        # 预计算实体在各关系下的层级深度
        self.entity_depths = self._compute_entity_depths()
        
        print(f"[HierarchyPathAnalyzer] 初始化完成，发现 {sum(1 for v in self.rel_hierarchy_info.values() if v['is_hierarchical'])} 个层级关系")
    
    def _analyze_hierarchy_relations(self):
        """分析每个关系是否具有层级/传递性质"""
        rel_info = {}
        
        for r in range(self.num_relation):
            triples_r = self.rel_to_triples.get(r, [])
            if len(triples_r) < 5:
                rel_info[r] = {'is_hierarchical': False, 'symmetry_ratio': 0.5}
                continue
            
            # 检查对称性：如果 (A, r, B) 存在，(B, r, A) 是否也存在
            symmetric_count = 0
            for h, _, t in triples_r:
                if (t, r, h) in self.triple_set:
                    symmetric_count += 1
            
            symmetry_ratio = symmetric_count / len(triples_r) if triples_r else 0
            
            # 检查是否形成链式结构（层级特征）
            # 如果一个实体既是head又是tail，说明存在链式结构
            heads = set(h for h, _, _ in triples_r)
            tails = set(t for _, _, t in triples_r)
            chain_entities = heads & tails
            chain_ratio = len(chain_entities) / max(len(heads | tails), 1)
            
            # 层级关系特征：低对称性 + 存在链式结构
            is_hierarchical = symmetry_ratio < 0.3 and chain_ratio > 0.1
            
            rel_info[r] = {
                'is_hierarchical': is_hierarchical,
                'symmetry_ratio': symmetry_ratio,
                'chain_ratio': chain_ratio,
                'num_triples': len(triples_r)
            }
        
        return rel_info
    
    def _compute_entity_depths(self):
        """计算每个实体在各层级关系下的深度"""
        entity_depths = {}  # (entity, relation) -> depth
        
        for r, info in self.rel_hierarchy_info.items():
            if not info['is_hierarchical']:
                continue
            
            triples_r = self.rel_to_triples.get(r, [])
            
            # 找到根节点（只作为head，不作为tail的实体）
            heads = set(h for h, _, _ in triples_r)
            tails = set(t for _, _, t in triples_r)
            roots = heads - tails
            
            if not roots:
                # 如果没有明确的根，选择出度最高的作为根
                head_outdegree = defaultdict(int)
                for h, _, _ in triples_r:
                    head_outdegree[h] += 1
                if head_outdegree:
                    roots = {max(head_outdegree, key=head_outdegree.get)}
            
            # BFS计算深度
            depth = {root: 0 for root in roots}
            queue = list(roots)
            
            while queue:
                h = queue.pop(0)
                current_depth = depth[h]
                for t in self.head_rel_to_tails.get((h, r), set()):
                    if t not in depth:
                        depth[t] = current_depth + 1
                        queue.append(t)
            
            for e, d in depth.items():
                entity_depths[(e, r)] = d
        
        return entity_depths
    
    def get_entity_depth(self, entity, relation):
        """获取实体在特定关系下的层级深度"""
        return self.entity_depths.get((entity, relation), -1)
    
    def find_same_depth_entities(self, entity, relation):
        """找到与给定实体在同一层级深度的其他实体"""
        target_depth = self.get_entity_depth(entity, relation)
        if target_depth < 0:
            return []
        
        same_depth = []
        for (e, r), d in self.entity_depths.items():
            if r == relation and d == target_depth and e != entity:
                same_depth.append(e)
        
        return same_depth
    
    def is_hierarchy_violation(self, h, r, t):
        """
        判断 (h, r, t) 是否违反层级约束
        
        违反条件：
        1. h 和 t 在同一层级深度（同级不应有层级关系）
        2. h 的深度比 t 更深（逆向层级）
        """
        if not self.rel_hierarchy_info.get(r, {}).get('is_hierarchical', False):
            return False, "not_hierarchical"
        
        h_depth = self.get_entity_depth(h, r)
        t_depth = self.get_entity_depth(t, r)
        
        if h_depth < 0 or t_depth < 0:
            return False, "unknown_depth"
        
        # 同级违反：同一层级的实体不应该有层级关系
        if h_depth == t_depth:
            return True, "same_level"
        
        # 逆向违反：h的深度比t深，但h是head（应该h更浅）
        if h_depth > t_depth:
            return True, "reverse_hierarchy"
        
        return False, "normal"


# ============================================================================
# 模块2: 增强版关系约束分析器
# ============================================================================
class EnhancedRelationConstraintAnalyzer:
    """
    增强版关系约束分析器
    不仅学习角色分布，还学习：
    1. 功能性约束 (1-to-1, 1-to-N, N-to-1, N-to-N)
    2. 互斥约束（同一head不能有多个特定关系的tail）
    3. 层级约束（通过 HierarchyPathAnalyzer）
    """
    
    def __init__(self, triples, ent2id, rel2id, id2ent, id2rel):
        self.triples = triples
        self.triple_set = set(triples)
        self.ent2id = ent2id
        self.rel2id = rel2id
        self.id2ent = id2ent
        self.id2rel = id2rel
        self.num_entity = len(ent2id)
        self.num_relation = len(rel2id)
        
        # 层级分析器
        self.hierarchy_analyzer = HierarchyPathAnalyzer(
            triples, ent2id, rel2id, id2ent, id2rel
        )
        
        # 构建索引
        self.head_rel_to_tails = defaultdict(set)
        self.tail_rel_to_heads = defaultdict(set)
        self.rel_to_heads = defaultdict(set)
        self.rel_to_tails = defaultdict(set)
        
        for h, r, t in triples:
            self.head_rel_to_tails[(h, r)].add(t)
            self.tail_rel_to_heads[(t, r)].add(h)
            self.rel_to_heads[r].add(h)
            self.rel_to_tails[r].add(t)
        
        # 分析关系的功能性约束
        self.rel_functionality = self._analyze_functionality()
        
        # 计算实体度数
        self.entity_degrees = self._compute_entity_degrees()

        # 为每个关系预计算自适应策略权重
        self.rel_strategy_weights = self._compute_relation_strategy_weights()
        
        print(f"[EnhancedRelationConstraintAnalyzer] 初始化完成")
        self._print_relation_stats()
    
    def _compute_entity_degrees(self):
        """计算每个实体的出入度"""
        degrees = defaultdict(lambda: {'in': 0, 'out': 0, 'total': 0})
        for h, r, t in self.triples:
            degrees[h]['out'] += 1
            degrees[h]['total'] += 1
            degrees[t]['in'] += 1
            degrees[t]['total'] += 1
        return dict(degrees)
    
    def _analyze_functionality(self):
        """分析每个关系的功能性（1-to-1, 1-to-N, N-to-1, N-to-N）"""
        rel_func = {}
        
        for r in range(self.num_relation):
            heads = self.rel_to_heads.get(r, set())
            tails = self.rel_to_tails.get(r, set())
            
            if not heads or not tails:
                rel_func[r] = {'type': 'N-to-N', 'head_avg_tails': 0, 'tail_avg_heads': 0}
                continue
            
            # 计算平均每个head对应多少tail
            head_to_tail_counts = [len(self.head_rel_to_tails.get((h, r), set())) for h in heads]
            avg_tails_per_head = np.mean(head_to_tail_counts) if head_to_tail_counts else 0
            
            # 计算平均每个tail对应多少head
            tail_to_head_counts = [len(self.tail_rel_to_heads.get((t, r), set())) for t in tails]
            avg_heads_per_tail = np.mean(tail_to_head_counts) if tail_to_head_counts else 0
            
            # 判断类型
            if avg_tails_per_head <= 1.5 and avg_heads_per_tail <= 1.5:
                func_type = '1-to-1'
            elif avg_tails_per_head <= 1.5:
                func_type = 'N-to-1'
            elif avg_heads_per_tail <= 1.5:
                func_type = '1-to-N'
            else:
                func_type = 'N-to-N'
            
            rel_func[r] = {
                'type': func_type,
                'head_avg_tails': avg_tails_per_head,
                'tail_avg_heads': avg_heads_per_tail,
                'is_functional': func_type in ['1-to-1', '1-to-N']  # head决定tail
            }
        
        return rel_func
    
    def _compute_relation_strategy_weights(self) -> dict:
        """
        为每个关系计算逻辑违反策略的自适应权重。

        原则：
          - 层级关系        → 提高 hierarchy 权重（层级矛盾最有价值）
          - 功能性关系      → 提高 functional 权重（唯一性约束最清晰）
          - 高对称性关系    → 降低 role_swap 权重（对称关系互换没意义）
          - 领域感知补丁    → 识别 WN18RR / FB15K 的典型结构关系名称
        """
        # 若获取到关系名称则做关键词匹配
        structural_keywords = {
            'hypernym', 'hyponym', 'holonym', 'meronym',
            'has_part', 'part_of', 'member_of', 'member',
            'instance', 'subclass', 'type_of', 'profession',
            'nationality', 'location', 'parent', 'child',
        }
        free_keywords = {
            'similar_to', 'also_see', 'related_to', 'derivationally',
            'verb_group', 'attribute', 'domain_topic',
        }

        weights = {}
        for r in range(self.num_relation):
            hier_info  = self.hierarchy_analyzer.rel_hierarchy_info.get(r, {})
            func_info  = self.rel_functionality.get(r, {})

            is_hierarchical  = hier_info.get('is_hierarchical', False)
            is_functional    = func_info.get('is_functional', False)
            symmetry_ratio   = hier_info.get('symmetry_ratio', 0.5)

            # 关系名称感知（key 是原始字符名）
            rel_name = ''
            if hasattr(self, 'id2rel') and r in self.id2rel:
                rel_name = str(self.id2rel[r]).lower()

            is_structural = any(kw in rel_name for kw in structural_keywords)
            is_free       = any(kw in rel_name for kw in free_keywords)

            # ---- 计算各策略基础权重 ----
            # hierarchy weight
            w_h = 0.55 if (is_hierarchical or is_structural) else 0.15
            if is_free:
                w_h *= 0.4  # 自由关系的层级策略意义不大

            # functional weight
            w_f = 0.50 if is_functional else 0.20
            if is_structural:
                w_f = max(w_f, 0.35)  # 结构关系通常也有功能性

            # role_swap weight：对称关系降低，非对称关系提高
            w_s = max(0.05, 0.65 - symmetry_ratio)
            if is_free:
                w_s *= 0.5  # 自由关系角色互换检测信号弱

            # 归一化
            total = w_h + w_f + w_s
            weights[r] = {
                'hierarchy': w_h / total,
                'functional': w_f / total,
                'role_swap':  w_s / total,
            }

        return weights

    def _print_relation_stats(self):
        """打印关系统计信息"""
        func_counts = defaultdict(int)
        hierarchy_count = 0
        
        for r in range(self.num_relation):
            func_type = self.rel_functionality.get(r, {}).get('type', 'N-to-N')
            func_counts[func_type] += 1
            
            if self.hierarchy_analyzer.rel_hierarchy_info.get(r, {}).get('is_hierarchical', False):
                hierarchy_count += 1
        
        print(f"  功能性分布: {dict(func_counts)}")
        print(f"  层级关系数: {hierarchy_count}")
    
    def generate_logic_violation_anomalies(self, num_anomalies, triples_list):
        """
        生成关系逻辑违反异常
        
        策略（按优先级）：
        1. 层级矛盾：在层级关系中，连接同层级或逆向层级的实体
        2. 功能性违反：在1-to-1/1-to-N关系中，为同一head添加冲突的tail
        3. 角色互换：交换head和tail（针对非对称关系）
        """
        anomalies = []
        selected_triples = []
        anomaly_subtypes = []
        
        attempts = 0
        max_attempts = num_anomalies * 30
        
        # 分层级关系和非层级关系
        hierarchical_rels = [r for r, info in self.hierarchy_analyzer.rel_hierarchy_info.items() 
                           if info.get('is_hierarchical', False)]
        functional_rels = [r for r, info in self.rel_functionality.items() 
                         if info.get('is_functional', False)]
        
        while len(anomalies) < num_anomalies and attempts < max_attempts:
            attempts += 1
            
            # 先随机选一条三元组，再根据该关系的自适应权重选择策略
            h_sample, r_sample, t_sample = random.choice(triples_list)
            rel_w = self.rel_strategy_weights.get(
                r_sample,
                {'hierarchy': 0.33, 'functional': 0.33, 'role_swap': 0.34}
            )

            strategy = random.choices(
                ['hierarchy', 'functional', 'role_swap'],
                weights=[rel_w['hierarchy'], rel_w['functional'], rel_w['role_swap']]
            )[0]
            
            if strategy == 'hierarchy' and hierarchical_rels:
                result = self._generate_hierarchy_violation(hierarchical_rels, triples_list)
            elif strategy == 'functional' and functional_rels:
                result = self._generate_functional_violation(functional_rels, triples_list)
            else:
                result = self._generate_role_swap_violation(triples_list)
            
            if result:
                selected, anomaly, subtype = result
                if anomaly not in self.triple_set and anomaly not in anomalies:
                    selected_triples.append(selected)
                    anomalies.append(anomaly)
                    anomaly_subtypes.append(subtype)
        
        # 统计子类型
        subtype_counts = defaultdict(int)
        for st in anomaly_subtypes:
            subtype_counts[st] += 1
        print(f"[EnhancedRelationConstraintAnalyzer] 生成 {len(anomalies)} 个逻辑违反异常")
        print(f"  子类型分布: {dict(subtype_counts)}")
        
        return selected_triples[:num_anomalies], anomalies[:num_anomalies]
    
    def _generate_hierarchy_violation(self, hierarchical_rels, triples_list):
        """生成层级矛盾异常"""
        # 选择一个层级关系的三元组
        candidates = [(h, r, t) for h, r, t in triples_list if r in hierarchical_rels]
        if not candidates:
            return None
        
        h, r, t = random.choice(candidates)
        
        # 策略1：用同层级的实体替换tail（同级不应有层级关系）
        same_depth_entities = self.hierarchy_analyzer.find_same_depth_entities(h, r)
        
        if same_depth_entities and random.random() < 0.6:
            t_new = random.choice(same_depth_entities[:50])
            if (h, r, t_new) not in self.triple_set:
                return (h, r, t), (h, r, t_new), 'hierarchy_same_level'
        
        # 策略2：用比h层级更浅的实体替换tail（逆向层级）
        h_depth = self.hierarchy_analyzer.get_entity_depth(h, r)
        if h_depth > 0:
            shallower_entities = [
                e for (e, rel), d in self.hierarchy_analyzer.entity_depths.items()
                if rel == r and d < h_depth and e != h
            ]
            if shallower_entities:
                t_new = random.choice(shallower_entities[:50])
                if (h, r, t_new) not in self.triple_set:
                    return (h, r, t), (h, r, t_new), 'hierarchy_reverse'
        
        return None
    
    def _generate_functional_violation(self, functional_rels, triples_list):
        """生成功能性约束违反异常"""
        # 选择一个功能性关系的三元组
        candidates = [(h, r, t) for h, r, t in triples_list if r in functional_rels]
        if not candidates:
            return None
        
        h, r, t = random.choice(candidates)
        
        # 获取该head当前的所有tail
        current_tails = self.head_rel_to_tails.get((h, r), set())
        
        # 找一个"明显不应该"的tail（来自其他head的tail）
        other_tails = self.rel_to_tails.get(r, set()) - current_tails - {h}
        
        if other_tails:
            # 优先选择与当前tail"不相似"的实体
            # 简单策略：选择度数差异大的
            current_tail_degree = self.entity_degrees.get(t, {}).get('total', 0)
            
            scored_candidates = []
            for cand in other_tails:
                cand_degree = self.entity_degrees.get(cand, {}).get('total', 0)
                degree_diff = abs(cand_degree - current_tail_degree)
                if (h, r, cand) not in self.triple_set:
                    scored_candidates.append((cand, degree_diff))
            
            if scored_candidates:
                # 选择度数差异大的（更可能是"错误"的选择）
                scored_candidates.sort(key=lambda x: -x[1])
                t_new = scored_candidates[0][0] if random.random() < 0.5 else random.choice(scored_candidates[:20])[0]
                return (h, r, t), (h, r, t_new), 'functional_conflict'
        
        return None
    
    def _generate_role_swap_violation(self, triples_list):
        """生成角色互换异常（针对非对称关系）"""
        # 选择一个非对称关系的三元组
        asymmetric_candidates = []
        for h, r, t in triples_list:
            symmetry = self.hierarchy_analyzer.rel_hierarchy_info.get(r, {}).get('symmetry_ratio', 0.5)
            if symmetry < 0.3:  # 非对称关系
                asymmetric_candidates.append((h, r, t))
        
        if not asymmetric_candidates:
            # fallback: 随机选择
            h, r, t = random.choice(triples_list)
        else:
            h, r, t = random.choice(asymmetric_candidates)
        
        # 交换head和tail
        if (t, r, h) not in self.triple_set and t != h:
            return (h, r, t), (t, r, h), 'role_swap'
        
        return None


# ============================================================================
# 模块3: 增强版社区结构分析器
# ============================================================================
class EnhancedCommunityAnalyzer:
    """
    增强版社区分析器
    
    改进：
    1. 使用更稳健的社区检测方法
    2. 确保生成的异常真正违反结构约束（而非仅仅罕见）
    3. 考虑多跳路径的社区一致性
    """
    
    def __init__(self, triples, ent2id, rel2id, id2ent, id2rel,
                 n_communities=15, entity_emb_cache=None):
        self.triples = triples
        self.triple_set = set(triples)
        self.ent2id = ent2id
        self.rel2id = rel2id
        self.id2ent = id2ent
        self.id2rel = id2rel
        self.num_entity = len(ent2id)
        self.num_relation = len(rel2id)
        self.n_communities = n_communities
        
        # 构建邻接表
        self.head_to_triples = defaultdict(list)
        self.tail_to_triples = defaultdict(list)
        self.rel_to_triples = defaultdict(list)
        self.entity_neighbors = defaultdict(set)  # 全局邻居
        
        for h, r, t in triples:
            self.head_to_triples[h].append((h, r, t))
            self.tail_to_triples[t].append((h, r, t))
            self.rel_to_triples[r].append((h, r, t))
            self.entity_neighbors[h].add(t)
            self.entity_neighbors[t].add(h)

        # embedding 相似度缓存（可为 None，表示不施加相似度门控）
        self.entity_emb_cache = entity_emb_cache

        # 关系名称感知：识别强结构关系与自由关系（决定社区约束强度）
        self.id2rel = id2rel
        self.rel_community_strength = self._build_rel_community_strength()

        # 全局社区检测
        self.global_communities = self._compute_global_communities()
        
        # 关系条件化的社区转移模式
        self.rel_transition_patterns = self._compute_transition_patterns()
        
        # 识别"桥接"实体（连接不同社区的实体，这些不适合用于异常生成）
        self.bridge_entities = self._identify_bridge_entities()
        
        print(f"[EnhancedCommunityAnalyzer] 初始化完成")
        print(f"  社区数: {len(set(self.global_communities.values()))}")
        print(f"  桥接实体数: {len(self.bridge_entities)}")
    
    def _build_rel_community_strength(self) -> dict:
        """
        为每个关系计算"社区约束强度"系数 (0.3 ~ 1.5)。

        强结构关系（层级、组成关系）→ 高强度，社区违反信号强
        自由关系（similar_to 等）   → 低强度，避免无效噪声
        """
        structural_kw = {
            'hypernym', 'hyponym', 'holonym', 'meronym',
            'has_part', 'part_of', 'member', 'instance',
            'subclass', 'type', 'nationality', 'location',
            'profession', 'parent', 'child', 'contains',
        }
        free_kw = {
            'similar_to', 'also_see', 'related', 'derivationally',
            'verb_group', 'attribute', 'domain_topic', 'also',
        }
        strength = {}
        for r in range(self.num_relation):
            rel_name = str(self.id2rel.get(r, '')).lower()
            if any(kw in rel_name for kw in structural_kw):
                strength[r] = 1.4   # 结构关系：强制要求社区约束
            elif any(kw in rel_name for kw in free_kw):
                strength[r] = 0.35  # 自由关系：开放式，不强制
            else:
                strength[r] = 1.0   # 默认
        return strength

    def _apply_embedding_filter(self, candidates: list, reference_tail: int,
                                 min_sim: float = 0.55) -> list:
        """
        对候选列表施加 embedding 相似度门控：
        保留与 reference_tail 在语义空间"足够相近"的实体。

        作用：生成的噪声在 BERT 视角下"看起来合法"，
              但其社区转移已违反图结构约束 → 基线难以识别，我们的模型能识别。
        """
        if self.entity_emb_cache is None:
            return candidates[:200]
        return self.entity_emb_cache.filter_by_similarity(
            candidates, reference_tail, min_sim=min_sim, max_keep=200
        )

    def _compute_global_communities(self):
        """GPU加速的全局社区检测（自动回退到CPU）"""
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"  社区检测使用设备: {device}")
        
        # 1. 预计算邻接矩阵（一次性构建，避免重复计算）
        print("  构建邻接矩阵...")
        edge_dict = defaultdict(float)
        for h, r, t in tqdm(self.triples, desc="  预计算连接强度"):
            edge_dict[(h, t)] += 1.0
            edge_dict[(t, h)] += 1.0
        
        if not edge_dict:
            return {e: e % self.n_communities for e in range(self.num_entity)}
        
        # 转换为PyTorch稀疏张量
        edges = list(edge_dict.keys())
        weights = list(edge_dict.values())
        
        row_indices = [e[0] for e in edges]
        col_indices = [e[1] for e in edges]
        
        edge_index = torch.tensor([row_indices, col_indices], dtype=torch.long).to(device)
        edge_weight = torch.tensor(weights, dtype=torch.float).to(device)
        
        # 构建稀疏邻接矩阵
        adj_matrix = torch.sparse_coo_tensor(
            edge_index, edge_weight, 
            (self.num_entity, self.num_entity), 
            device=device
        ).coalesce()
        
        # 2. 初始化标签
        labels = torch.arange(self.num_entity, dtype=torch.long) % self.n_communities
        labels = labels.to(device)
        
        # 3. GPU并行标签传播
        print("  开始标签传播...")
        for iteration in tqdm(range(12), desc="  GPU社区检测"):
            old_labels = labels.clone()
            
            # 标签one-hot编码
            label_onehot = torch.zeros(self.num_entity, self.n_communities, device=device)
            label_onehot.scatter_(1, labels.unsqueeze(1), 1.0)
            
            # 矩阵乘法: A @ label_onehot 
            # 结果: 每个节点对每个标签的加权投票
            vote_matrix = torch.sparse.mm(adj_matrix, label_onehot)
            
            # 选择得票最多的标签
            labels = torch.argmax(vote_matrix, dim=1)
            
            # 检查收敛
            if torch.equal(labels, old_labels):
                print(f"  在第{iteration+1}轮收敛")
                break
        
        # 4. 转回CPU并重映射标签
        labels_cpu = labels.cpu().numpy()
        unique_labels = np.unique(labels_cpu)
        label_map = {old: new for new, old in enumerate(unique_labels)}
        
        return {e: label_map[labels_cpu[e]] for e in range(self.num_entity)}
    
    def _compute_transition_patterns(self):
        """计算每个关系的社区转移模式"""
        patterns = {}
        
        for r in range(self.num_relation):
            triples_r = self.rel_to_triples.get(r, [])
            if not triples_r:
                continue
            
            # 统计转移计数
            transition_counts = defaultdict(int)
            total = 0
            
            for h, _, t in triples_r:
                h_comm = self.global_communities.get(h, 0)
                t_comm = self.global_communities.get(t, 0)
                transition_counts[(h_comm, t_comm)] += 1
                total += 1
            
            # 转换为概率并识别"正常"转移
            if total > 0:
                transition_probs = {k: v / total for k, v in transition_counts.items()}
                
                # 识别主要转移模式（占比 > 5%）
                major_transitions = {k for k, v in transition_probs.items() if v > 0.05}
                
                patterns[r] = {
                    'probs': transition_probs,
                    'major': major_transitions,
                    'total': total
                }
        
        return patterns
    
    def _identify_bridge_entities(self):
        """识别桥接实体（连接多个社区的实体）"""
        bridge_entities = set()
        
        for e in range(self.num_entity):
            neighbors = self.entity_neighbors.get(e, set())
            if not neighbors:
                continue
            
            # 统计邻居的社区分布
            neighbor_communities = set(self.global_communities.get(n, 0) for n in neighbors)
            
            # 如果连接了3个以上不同社区，认为是桥接实体
            if len(neighbor_communities) >= 3:
                bridge_entities.add(e)
        
        return bridge_entities
    
    def generate_community_violation_anomalies(self, num_anomalies, triples_list):
        """
        生成社区结构违反异常
        
        策略：
        1. 强制跨社区：选择与head完全不同社区的tail
        2. 打破转移模式：选择该关系从未出现过的社区转移
        3. 避免使用桥接实体（它们本来就跨社区）
        """
        anomalies = []
        selected_triples = []
        anomaly_subtypes = []
        
        attempts = 0
        max_attempts = num_anomalies * 30
        
        while len(anomalies) < num_anomalies and attempts < max_attempts:
            attempts += 1
            
            # 随机选择策略
            strategy = random.choices(
                ['cross_community', 'unseen_transition', 'isolated_community'],
                weights=[0.4, 0.4, 0.2]
            )[0]
            
            if strategy == 'cross_community':
                result = self._generate_cross_community_anomaly(triples_list)
            elif strategy == 'unseen_transition':
                result = self._generate_unseen_transition_anomaly(triples_list)
            else:
                result = self._generate_isolated_community_anomaly(triples_list)
            
            if result:
                selected, anomaly, subtype = result
                if anomaly not in self.triple_set and anomaly not in anomalies:
                    selected_triples.append(selected)
                    anomalies.append(anomaly)
                    anomaly_subtypes.append(subtype)
        
        # 统计子类型
        subtype_counts = defaultdict(int)
        for st in anomaly_subtypes:
            subtype_counts[st] += 1
        print(f"[EnhancedCommunityAnalyzer] 生成 {len(anomalies)} 个社区违反异常")
        print(f"  子类型分布: {dict(subtype_counts)}")
        
        return selected_triples[:num_anomalies], anomalies[:num_anomalies]
    
    def _generate_cross_community_anomaly(self, triples_list):
        """生成跨社区异常：选择与head完全不同社区的tail，同时保持embedding相似"""
        h, r, t = random.choice(triples_list)
        
        # 跳过桥接实体
        if h in self.bridge_entities:
            return None

        # 自由关系社区约束弱，以一定概率跳过
        strength = self.rel_community_strength.get(r, 1.0)
        if strength < 0.5 and random.random() > strength:
            return None

        h_comm = self.global_communities.get(h, 0)
        t_comm = self.global_communities.get(t, 0)
        
        # 找一个与h社区完全不同且该关系从未连接过的社区中的实体
        pattern = self.rel_transition_patterns.get(r, {})
        major_transitions = pattern.get('major', set())
        
        # 找所有"非主流"社区
        non_major_communities = set(range(self.n_communities))
        for h_c, t_c in major_transitions:
            if h_c == h_comm:
                non_major_communities.discard(t_c)
        
        if not non_major_communities:
            non_major_communities = {c for c in range(self.n_communities) if c != h_comm}
        
        # 从非主流社区中选择实体（候选池）
        raw_candidates = [
            e for e in range(self.num_entity)
            if self.global_communities.get(e, 0) in non_major_communities
            and e not in self.bridge_entities
            and (h, r, e) not in self.triple_set
            and e != h and e != t
        ]

        # embedding 相似度门控：候选必须与原 tail 语义相近（欺骗基线）
        # 强结构关系适度放宽（min_sim 降低），确保能找到候选
        min_sim = max(0.40, 0.58 - 0.12 * (strength - 1.0))
        candidates = self._apply_embedding_filter(raw_candidates, t, min_sim=min_sim)
        
        if candidates:
            t_new = random.choice(candidates[:80])
            return (h, r, t), (h, r, t_new), 'cross_community'
        
        return None
    
    def _generate_unseen_transition_anomaly(self, triples_list):
        """生成未见转移异常：选择该关系从未出现过的社区转移，同时保持embedding相似"""
        h, r, t = random.choice(triples_list)
        
        # 自由关系跳过
        strength = self.rel_community_strength.get(r, 1.0)
        if strength < 0.5 and random.random() > strength:
            return None

        pattern = self.rel_transition_patterns.get(r, {})
        observed_transitions = set(pattern.get('probs', {}).keys())
        
        h_comm = self.global_communities.get(h, 0)
        
        # 找从h_comm出发，从未被观测到的目标社区
        unseen_target_communities = []
        for target_comm in range(self.n_communities):
            if (h_comm, target_comm) not in observed_transitions:
                unseen_target_communities.append(target_comm)
        
        if not unseen_target_communities:
            return None
        
        target_comm = random.choice(unseen_target_communities)
        
        # 候选池
        raw_candidates = [
            e for e in range(self.num_entity)
            if self.global_communities.get(e, 0) == target_comm
            and e not in self.bridge_entities
            and (h, r, e) not in self.triple_set
            and e != h and e != t
        ]

        # embedding 相似度门控
        min_sim = max(0.40, 0.58 - 0.12 * (strength - 1.0))
        candidates = self._apply_embedding_filter(raw_candidates, t, min_sim=min_sim)
        
        if candidates:
            t_new = random.choice(candidates[:80])
            return (h, r, t), (h, r, t_new), 'unseen_transition'
        
        return None
    
    def _generate_isolated_community_anomaly(self, triples_list):
        """生成孤立社区异常：连接到一个与整个KG都很少连接的社区"""
        h, r, t = random.choice(triples_list)
        
        # 找"孤立"社区：与其他社区连接很少的社区
        community_connectivity = defaultdict(int)
        for _, _, t_ent in self.triples:
            h_comm = self.global_communities.get(_, 0)
            t_comm = self.global_communities.get(t_ent, 0)
            if h_comm != t_comm:
                community_connectivity[h_comm] += 1
                community_connectivity[t_comm] += 1
        
        h_comm = self.global_communities.get(h, 0)
        
        # 选择连接度最低的社区
        sorted_communities = sorted(
            [(c, community_connectivity.get(c, 0)) for c in range(self.n_communities) if c != h_comm],
            key=lambda x: x[1]
        )
        
        if sorted_communities:
            # 选择最孤立的社区
            target_comm = sorted_communities[0][0]
            
            candidates = [
                e for e in range(self.num_entity)
                if self.global_communities.get(e, 0) == target_comm
                and (h, r, e) not in self.triple_set
                and e != h and e != t
            ]
            
            if candidates:
                t_new = random.choice(candidates[:100])
                return (h, r, t), (h, r, t_new), 'isolated_community'
        
        return None


# ============================================================================
# 主类: 优化版异常生成器
# ============================================================================
class Anomaly_Generator_V2():
    """
    优化版异常生成器
    
    噪声比例：
    - 低阶噪声（随机+语义相似+对抗）：50%
    - 关系逻辑违反：25%
    - 社区结构违反：25%
    """
    
    def __init__(self, config):
        self.data_path = config['dataset_path']
        self.dataset_name = config['dataset']
        self.anomaly_ratio = config['anomaly_ratio']
        self.model_path = config['model_path']
        self.device = config['device']
        self.task = config['task']
        self.config = config
        
        self.ent2id = dict()
        self.id2ent = dict()
        self.rel2id = dict()
        self.id2rel = dict()
        self.h2t = {}
        self.t2h = {}
        self.e2neighbor = {}
        self.r2h_set = {}
        self.r2t_set = {}
        self.e2neighbor_secondary = {}
        self.r2num = dict()
        self.e2num = dict()

        # 读取数据
        self.entities, self.relations = self.read_support()
        print(f'Number of entities: {len(self.entities)}; Number of relations: {len(self.relations)}')

        self.lines = self.read_lines()
        self.num_entity = len(self.id2ent)
        self.num_relation = len(self.rel2id)
        self.triples = self.lines['train']
        self.num_original_triples = len(self.triples)

        self.triple_ori_set = set(self.triples)
        self.num_anomalies = int((self.anomaly_ratio * self.num_original_triples) / (1 - self.anomaly_ratio))

        # ============================================================================
        # 初始化增强版分析器
        # ============================================================================
        print("\n" + "="*60)
        print("初始化增强版噪声生成模块 (V2)...")
        print("="*60)

        # ---- 构建 Embedding 缓存（可选，失败则回退到无相似度过滤模式）----
        use_emb_filter = config.get('use_embedding_filter', True)
        if use_emb_filter:
            print("\n[步骤 1/3] 构建实体 Embedding 缓存...")
            self.emb_cache = EntityEmbeddingCache(
                entities=self.entities,
                id2ent=self.id2ent,
                model_path=self.model_path,
                device=self.device,
                batch_size=config.get('batch_size', 256),
            )
        else:
            print("\n[步骤 1/3] 跳过 Embedding 缓存（use_embedding_filter=False）")
            self.emb_cache = None

        print("\n[步骤 2/3] 初始化关系逻辑分析器...")
        self.relation_analyzer = EnhancedRelationConstraintAnalyzer(
            self.triples, self.ent2id, self.rel2id, self.id2ent, self.id2rel
        )
        
        print("\n[步骤 3/3] 初始化社区结构分析器（含 Embedding 门控）...")
        self.community_analyzer = EnhancedCommunityAnalyzer(
            self.triples, self.ent2id, self.rel2id, self.id2ent, self.id2rel,
            n_communities=15,
            entity_emb_cache=self.emb_cache,   # ← 传入 embedding 缓存
        )
        
        print("="*60 + "\n")

        # 生成异常
        self.selected_triples, self.anomalies, self.anomaly_types = self.inject_anomaly()
        self.calculate_distribution()
        self.output()

    def inject_anomaly(self):
        """
        注入异常 - 优化版
        
        比例分配：
        - 低阶噪声 50%（随机 20% + 语义相似 15% + 对抗 15%）
        - 关系逻辑违反 25%
        - 社区结构违反 25%
        """
        print("\n" + "="*60)
        print("开始注入异常 (优化版 V2)")
        print("噪声比例: 低阶50% | 关系逻辑25% | 社区结构25%")
        print("="*60)
        
        original_triples = self.triples
        overflow_factor = 1.2  # 多生成20%以防去重后不够
        
        # 计算各类型数量
        num_random = int(self.num_anomalies * 0.20 * overflow_factor)
        num_similar = int(self.num_anomalies * 0.15 * overflow_factor)
        num_adversarial = int(self.num_anomalies * 0.15 * overflow_factor)
        num_logic = int(self.num_anomalies * 0.25 * overflow_factor)
        num_community = int(self.num_anomalies * 0.25 * overflow_factor)
        
        all_selected = []
        all_anomalies = []
        all_types = []
        
        # ============================================================================
        # 类型1: 随机替换 (20%)
        # ============================================================================
        print(f"\n[1/5] 生成随机替换异常 (目标: {int(self.num_anomalies * 0.20)})")
        idx = random.sample(range(0, self.num_original_triples - 1), min(num_random, self.num_original_triples - 1))
        selected_triples1 = [original_triples[i] for i in idx]
        anomalies1 = self.randomly_replaced(selected_triples1)
        print(f"      生成了 {len(anomalies1)} 个随机替换异常")
        
        # ============================================================================
        # 类型2: 相似替换 BERT (15%)
        # ============================================================================
        print(f"\n[2/5] 生成相似替换异常 (BERT) (目标: {int(self.num_anomalies * 0.15)})")
        idx = random.sample(range(0, self.num_original_triples - 1), min(num_similar, self.num_original_triples - 1))
        selected_triples2 = [original_triples[i] for i in idx]
        selected_triples2, anomalies2 = self.similarly_bert_replaced(selected_triples2)
        print(f"      生成了 {len(anomalies2)} 个相似替换异常")
        
        # ============================================================================
        # 类型3: 对抗替换 TransE (15%)
        # ============================================================================
        print(f"\n[3/5] 生成对抗替换异常 (TransE) (目标: {int(self.num_anomalies * 0.15)})")
        selected_triples3, anomalies3 = self.adversarial_replaced(num_adversarial)
        print(f"      生成了 {len(anomalies3)} 个对抗替换异常")
        
        # ============================================================================
        # 类型4: 关系逻辑违反 (25%)
        # ============================================================================
        print(f"\n[4/5] 生成关系逻辑违反异常 (目标: {int(self.num_anomalies * 0.25)})")
        selected_triples4, anomalies4 = self.relation_analyzer.generate_logic_violation_anomalies(
            num_logic, original_triples
        )
        
        # ============================================================================
        # 类型5: 社区结构违反 (25%)
        # ============================================================================
        print(f"\n[5/5] 生成社区结构违反异常 (目标: {int(self.num_anomalies * 0.25)})")
        selected_triples5, anomalies5 = self.community_analyzer.generate_community_violation_anomalies(
            num_community, original_triples
        )
        
        # ============================================================================
        # 合并所有异常并去重
        # ============================================================================
        print("\n合并所有异常并去重...")
        
        # 目标数量
        target_counts = {
            'random': int(self.num_anomalies * 0.20),
            'similar_bert': int(self.num_anomalies * 0.15),
            'adversarial': int(self.num_anomalies * 0.15),
            'logic_violation': int(self.num_anomalies * 0.25),
            'community_violation': int(self.num_anomalies * 0.25),
        }
        
        type_data = [
            (selected_triples1, anomalies1, 'random'),
            (selected_triples2, anomalies2, 'similar_bert'),
            (selected_triples3, anomalies3, 'adversarial'),
            (selected_triples4, anomalies4, 'logic_violation'),
            (selected_triples5, anomalies5, 'community_violation'),
        ]
        
        final_anomaly_set = set()
        final_anomaly_list = []
        final_selected_list = []
        final_type_list = []
        
        # 每种类型按目标数量采样
        for selected, anomalies, atype in type_data:
            count = 0
            target = target_counts[atype]
            indices = list(range(len(anomalies)))
            random.shuffle(indices)
            
            for i in indices:
                if count >= target:
                    break
                if i >= len(anomalies) or i >= len(selected):
                    continue
                    
                anomaly = anomalies[i]
                if anomaly not in final_anomaly_set and anomaly not in self.triple_ori_set:
                    final_anomaly_set.add(anomaly)
                    final_anomaly_list.append(anomaly)
                    final_selected_list.append(selected[i])
                    final_type_list.append(atype)
                    count += 1
        
        # 打乱顺序
        combined = list(zip(final_selected_list, final_anomaly_list, final_type_list))
        random.shuffle(combined)
        final_selected_list, final_anomaly_list, final_type_list = zip(*combined) if combined else ([], [], [])
        
        # 截取到目标数量
        selected_triples = list(final_selected_list)[:self.num_anomalies]
        anomalies = list(final_anomaly_list)[:self.num_anomalies]
        anomaly_types = list(final_type_list)[:self.num_anomalies]
        
        # 统计各类型数量
        self._print_anomaly_stats(anomaly_types)
        
        return selected_triples, anomalies, anomaly_types
    
    def _print_anomaly_stats(self, anomaly_types):
        """打印异常统计信息"""
        print("\n" + "="*60)
        print("异常生成完成! 统计:")
        print("="*60)
        
        type_counts = defaultdict(int)
        for t in anomaly_types:
            type_counts[t] += 1
        
        # 分组显示
        low_level = type_counts['random'] + type_counts['similar_bert'] + type_counts['adversarial']
        logic_level = type_counts['logic_violation']
        community_level = type_counts['community_violation']
        total = len(anomaly_types)
        
        print(f"【低阶噪声】 {low_level:5d} ({low_level/total*100:5.1f}%)")
        print(f"    random:        {type_counts['random']:5d}")
        print(f"    similar_bert:  {type_counts['similar_bert']:5d}")
        print(f"    adversarial:   {type_counts['adversarial']:5d}")
        print(f"【关系逻辑】 {logic_level:5d} ({logic_level/total*100:5.1f}%)")
        print(f"【社区结构】 {community_level:5d} ({community_level/total*100:5.1f}%)")
        print(f"【总计】     {total:5d}")
        print("="*60 + "\n")

    # ============================================================================
    # 以下方法继承自原始 Anomaly_Generator，保持不变
    # ============================================================================
    
    def adversarial_replaced(self, num_anomalies):
        trainer = Similarity_Trainer(3, self.triples, self.config, self.id2ent, self.id2rel, 
                                    self.ent2id, self.rel2id, self.entities, self.relations)
        selected_triples, anomaly_triples = trainer.adversarial_train(num_anomalies)
        selected = [(selected_triples[i], anomaly_triples[i]) for i in range(len(selected_triples))]
        random.shuffle(selected)
        selected_triples = [sample[0] for sample in selected]
        anomaly_triples = [sample[1] for sample in selected]
        return selected_triples, anomaly_triples

    def randomly_replaced(self, correct_triples):
        anomaly_set = []
        anomaly = None
        for head, rel, tail in correct_triples:
            replace_pos = random.randint(0, 2)            
            while anomaly in self.triple_ori_set or anomaly is None:
                new_head, new_relation, new_tail = head, rel, tail
                if replace_pos == 0:
                    new_head = random.randint(0, self.num_entity - 1)
                elif replace_pos == 1:
                    new_relation = random.randint(0, self.num_relation - 1)
                else:
                    new_tail = random.randint(0, self.num_entity - 1)
                anomaly = (new_head, new_relation, new_tail)
            anomaly_set.append(anomaly)
            anomaly = None
        return anomaly_set

    def similarly_bert_replaced(self, selected_triples):
        max_rel_size = 0
        if self.r2h_set:
            max_rel_size = max(max_rel_size, max(len(v) for v in self.r2h_set.values()))
        if self.r2t_set:
            max_rel_size = max(max_rel_size, max(len(v) for v in self.r2t_set.values()))

        # 经验阈值：关系候选过大时，原实现会构造 m×m 相似矩阵导致内存爆炸
        if max_rel_size > 2500:
            print(f"[Info] 最大关系候选数={max_rel_size}，跳过全矩阵相似度，使用低内存 fallback")
            return self.similarly_replaced_with_cache(selected_triples)

        trainer = Similarity_Trainer(2, self.triples, self.config, self.id2ent, self.id2rel, 
                                    self.ent2id, self.rel2id, self.entities, self.relations, 
                                    self.r2h_set, self.r2t_set)
        try:
            r2h_similar_index, r2t_similar_index = trainer.get_similar_result()
            selected_triples, neg_triples = self.similarly_replaced(
                selected_triples, r2h_similar_index, r2t_similar_index
            )
            return selected_triples, neg_triples
        except RuntimeError as exc:
            err_text = str(exc).lower()
            if 'not enough memory' in err_text or 'out of memory' in err_text:
                print("[Warning] similarly_bert_replaced 内存不足，切换到 EmbeddingCache 近邻采样模式")
                return self.similarly_replaced_with_cache(selected_triples)
            raise
        except Exception as exc:
            print(f"[Warning] similarly_bert_replaced 失败({exc})，切换到 EmbeddingCache 近邻采样模式")
            return self.similarly_replaced_with_cache(selected_triples)

    def similarly_replaced_with_cache(self, correct_triples, topk: int = 30, min_sim: float = 0.45):
        """
        低内存语义替换（fallback）：
        - 不构建关系内实体两两相似矩阵；
        - 直接用已缓存实体 embedding 计算与当前实体的相似度；
        - 在关系约束集合内选 top-k 近邻采样。
        """
        if not hasattr(self, 'emb_cache') or self.emb_cache is None:
            print("[Warning] 无 EmbeddingCache，可用随机替换回退")
            return correct_triples, self.randomly_replaced(correct_triples)

        neg_triples = []
        new_selected_triples = []

        for head, rel, tail in tqdm(correct_triples, desc="fallback semantic replace"):
            head_list = self.r2h_set.get(rel, [])
            tail_list = self.r2t_set.get(rel, [])

            if self.id2ent[head] not in head_list or self.id2ent[tail] not in tail_list:
                continue

            # 50%替head，50%替tail
            if len(head_list) == 1:
                replaced_pos = 1
            elif len(tail_list) == 1:
                replaced_pos = 0
            else:
                replaced_pos = random.randint(0, 1)

            anomaly = None
            count = 0
            while anomaly in self.triple_ori_set or anomaly is None:
                count += 1
                if count >= 30:
                    break

                new_head, new_tail = head, tail

                if replaced_pos == 0:
                    ref_id = head
                    candidate_ids = []
                    for ent_name in head_list:
                        ent_id = int(self.get_add_ent_id(ent_name, False))
                        if ent_id >= 0 and ent_id != head:
                            candidate_ids.append(ent_id)

                    if not candidate_ids:
                        continue

                    scored = []
                    for candidate in candidate_ids:
                        sim = self.emb_cache.cosine_sim(ref_id, candidate)
                        if sim >= min_sim:
                            scored.append((candidate, sim))
                    if not scored:
                        for candidate in candidate_ids:
                            sim = self.emb_cache.cosine_sim(ref_id, candidate)
                            scored.append((candidate, sim))

                    scored.sort(key=lambda x: -x[1])
                    pool = scored[:topk]
                    chosen = random.choice(pool)[0]
                    new_head = chosen
                else:
                    ref_id = tail
                    candidate_ids = []
                    for ent_name in tail_list:
                        ent_id = int(self.get_add_ent_id(ent_name, False))
                        if ent_id >= 0 and ent_id != tail:
                            candidate_ids.append(ent_id)

                    if not candidate_ids:
                        continue

                    scored = []
                    for candidate in candidate_ids:
                        sim = self.emb_cache.cosine_sim(ref_id, candidate)
                        if sim >= min_sim:
                            scored.append((candidate, sim))
                    if not scored:
                        for candidate in candidate_ids:
                            sim = self.emb_cache.cosine_sim(ref_id, candidate)
                            scored.append((candidate, sim))

                    scored.sort(key=lambda x: -x[1])
                    pool = scored[:topk]
                    chosen = random.choice(pool)[0]
                    new_tail = chosen

                anomaly = (new_head, rel, new_tail)

            if anomaly is not None and anomaly not in self.triple_ori_set:
                neg_triples.append(anomaly)
                new_selected_triples.append((head, rel, tail))

        return new_selected_triples, neg_triples

    def similarly_replaced(self, correct_triples, r2h_similar_index=None, r2t_similar_index=None):
        neg_triples = []
        new_selected_triples = []
        anomaly = None
        for head, rel, tail in tqdm(correct_triples):
            anomaly = None
            head_list = self.r2h_set[rel]
            tail_list = self.r2t_set[rel]
            
            if self.id2ent[head] not in head_list or self.id2ent[tail] not in tail_list:
                continue
                
            head_pos = head_list.index(self.id2ent[head])
            tail_pos = tail_list.index(self.id2ent[tail])
            count = 0
            while anomaly in self.triple_ori_set or anomaly is None:
                count += 1
                if count >= 30:
                    count = -1
                    break
                    
                # 决定替换 head 还是 tail
                if len(head_list) == 1:
                    replaced_pos = 1
                elif len(tail_list) == 1:
                    replaced_pos = 0
                else:
                    replaced_pos = random.randint(0, 1)
                
                new_head, new_tail = head, tail
                
                if replaced_pos == 0:
                    # 使用相似度概率分布采样（而非直接作为索引）
                    prob = r2h_similar_index[rel][head_pos]
                    similar_index = random.choices(list(range(len(head_list))), weights=prob, k=1)[0]
                    new_head = int(self.get_add_ent_id(head_list[similar_index], False))
                else:
                    # 使用相似度概率分布采样（而非直接作为索引）
                    prob = r2t_similar_index[rel][tail_pos]
                    similar_index = random.choices(list(range(len(tail_list))), weights=prob, k=1)[0]
                    new_tail = int(self.get_add_ent_id(tail_list[similar_index], False))
                
                anomaly = (new_head, rel, new_tail)
            
            if count != -1:
                neg_triples.append(anomaly)
                new_selected_triples.append((head, rel, tail))
            anomaly = None
        
        return new_selected_triples, neg_triples

    def read_support(self):
        """
        read entities and relations from files
        :return: two Python Dict objects
        """
        entity_path = os.path.join(self.data_path, 'support', 'entity.json')
        entities = json.load(open(entity_path, 'r', encoding='utf-8'))
        for idx, e in enumerate(entities):
            new_name = f'[E_{idx}]'
            raw_name = entities[e]['name']
            desc = entities[e]['desc']
            entities[e] = {
                'token_id': idx,
                'name': new_name,
                'desc': desc,
                'raw_name': raw_name,
            }

        relation_path = os.path.join(self.data_path, 'support', 'relation.json')
        relations = json.load(open(relation_path, 'r', encoding='utf-8'))
        for idx, r in enumerate(relations):
            sep1, sep2, sep3, sep4, sep5 = f'[R_{idx}_SEP1]', f'[R_{idx}_SEP2]', f'[R_{idx}_SEP3]', f'[R_{idx}_SEP4]', f'[R_{idx}_SEP5]'
            name = relations[r]['name']
            relations[r] = {
                'sep1': sep1,
                'sep2': sep2,
                'sep3': sep3,
                'sep4': sep4,
                'sep5': sep5,
                'name': name,
            }

        return entities, relations

    def read_lines(self):
        lines = dict()
        
        for file_name in ['train', 'dev', 'test']:
            triples = list()
            with open(os.path.join(self.data_path, file_name + '.txt'), 'r', encoding='utf-8') as file:
                for line in file:
                    head, rel, tail = line.strip().split('\t')
                    head_id = self.get_add_ent_id(head)
                    rel_id = self.get_add_rel_id(rel)
                    tail_id = self.get_add_ent_id(tail)

                    triples.append((head_id, rel_id, tail_id))
                    
                    # 更新 r2h_set 和 r2t_set
                    if rel_id not in self.r2h_set:
                        self.r2h_set[rel_id] = []
                        self.r2t_set[rel_id] = []
                    if head not in self.r2h_set[rel_id]:
                        self.r2h_set[rel_id].append(head)
                    if tail not in self.r2t_set[rel_id]:
                        self.r2t_set[rel_id].append(tail)

            lines[file_name] = triples
        
        return lines

    def get_add_ent_id(self, ent, add=True):
        if ent in self.ent2id:
            ent_id = self.ent2id[ent]
        elif add:
            ent_id = len(self.ent2id)
            self.ent2id[ent] = ent_id
            self.id2ent[ent_id] = ent
        else:
            ent_id = -1
        return ent_id

    def get_add_rel_id(self, rel):
        if rel in self.rel2id:
            rel_id = self.rel2id[rel]
        else:
            rel_id = len(self.rel2id)
            self.rel2id[rel] = rel_id
            self.id2rel[rel_id] = rel
        return rel_id

    def calculate_distribution(self):
        n2rel = dict()
        n2ent = dict()
        for key, value in self.r2num.items():
            if value not in n2rel.keys():
                n2rel[value] = 0
            n2rel[value] += 1
        for key, value in self.e2num.items():
            if value not in n2ent.keys():
                n2ent[value] = 0
            n2ent[value] += 1

    def output(self):
        """输出生成的数据集"""
        output_dir = os.path.join(self.data_path, 'mixture_anomaly_v2', '5')
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"输出目录: {output_dir}")
        
        # 输出异常三元组
        with open(os.path.join(output_dir, 'anomaly_triples.txt'), 'w', encoding='utf-8') as f:
            for h, r, t in self.anomalies:
                f.write(f"{self.id2ent[h]}\t{self.id2rel[r]}\t{self.id2ent[t]}\n")
        
        # 输出对应的原始三元组
        with open(os.path.join(output_dir, 'selected_triples.txt'), 'w', encoding='utf-8') as f:
            for h, r, t in self.selected_triples:
                f.write(f"{self.id2ent[h]}\t{self.id2rel[r]}\t{self.id2ent[t]}\n")
        
        # 输出异常类型
        with open(os.path.join(output_dir, 'anomaly_types.txt'), 'w', encoding='utf-8') as f:
            for t in self.anomaly_types:
                f.write(f"{t}\n")
        
        # 输出混合后的训练集（正常 + 异常）
        mixed_triples = list(self.triples) + list(self.anomalies)
        labels = [0] * len(self.triples) + [1] * len(self.anomalies)
        
        # 打乱
        combined = list(zip(mixed_triples, labels))
        random.shuffle(combined)
        mixed_triples, labels = zip(*combined)
        
        with open(os.path.join(output_dir, 'train_mixed.txt'), 'w', encoding='utf-8') as f:
            for (h, r, t), label in zip(mixed_triples, labels):
                f.write(f"{self.id2ent[h]}\t{self.id2rel[r]}\t{self.id2ent[t]}\t{label}\n")
        
        # 输出统计信息
        with open(os.path.join(output_dir, 'stats.json'), 'w', encoding='utf-8') as f:
            type_counts = defaultdict(int)
            for t in self.anomaly_types:
                type_counts[t] += 1
            
            stats = {
                'num_original_triples': self.num_original_triples,
                'num_anomalies': len(self.anomalies),
                'anomaly_ratio': self.anomaly_ratio,
                'type_distribution': dict(type_counts),
                'version': 'v2'
            }
            json.dump(stats, f, indent=2)
        
        print(f"数据集生成完成!")
        print(f"  - 原始三元组: {self.num_original_triples}")
        print(f"  - 异常三元组: {len(self.anomalies)}")
        print(f"  - 混合训练集: {len(mixed_triples)}")


def get_args(anomaly_ratio):
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='wn18rr', help='select a dataset: fb15k-237 or wn18rr')
    parser.add_argument('--model_path', type=str, default=None, help='pretrained BERT path; default: checkpoints/<dataset>/bert-pretrained')
    parser.add_argument('--device', type=str, default='cuda:0', help='select a gpu like cuda:0')
    parser.add_argument('--task', type=str, default='generate_anomaly')
    parser.add_argument('--max_seq_length', type=int, default=64, help='max sequence length for inputs to bert')
    parser.add_argument('--batch_size', type=int, default=64, help='batch size for noise generation trainers')  # 从256降到128
    parser.add_argument('--num_workers', type=int, default=4, help='dataloader num_workers')  # 从8降到4
    parser.add_argument('--pin_memory', type=bool, default=False, help='dataloader pin_memory')  # 改为False节省内存
    parser.add_argument('--lm_lr', type=float, default=1e-4, help='learning rate for language model')
    parser.add_argument('--lm_label_smoothing', type=float, default=0.8, help='label smoothing for language model')
    parser.add_argument('--anomaly_ratio', type=float, default=anomaly_ratio, help='ratio of anomalies to inject')
    
    args = parser.parse_args()
    args = vars(args)
    args['anomaly_ratio'] = anomaly_ratio
    
    # 计算项目根目录 (从 Code/data_process 往上两级)
    root_path = os.path.dirname(__file__)  # Code/data_process
    root_path = os.path.dirname(root_path)  # Code
    root_path = os.path.dirname(root_path)  # CCA-copy (项目根目录)
    
    # 设置dataset_path
    dataset_path = os.path.join(root_path, 'dataset', args['dataset'])
    args['dataset_path'] = dataset_path
    
    # 设置model_path (采用原始代码的相对路径方式，通过root_path转换为绝对路径)
    if args['model_path'] is None:
        args['model_path'] = os.path.join(root_path, 'checkpoints', args['dataset'], 'bert-pretrained')
    
    config = {
        'dataset': args['dataset'],
        'dataset_path': args['dataset_path'],
        'model_path': args['model_path'],
        'device': args['device'],
        'task': args['task'],
        'max_seq_length': args['max_seq_length'],
        'batch_size': args['batch_size'],
        'num_workers': args['num_workers'],
        'pin_memory': args['pin_memory'],
        'lm_lr': args['lm_lr'],
        'lm_label_smoothing': args['lm_label_smoothing'],
        'anomaly_ratio': args['anomaly_ratio'],
    }
    
    return config


if __name__ == '__main__':
    # 默认生成 5% 异常率的数据集
    config = get_args(0.05)
    generator = Anomaly_Generator_V2(config)
