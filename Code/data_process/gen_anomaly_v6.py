"""
gen_anomaly_v5.py — 面向增强模块的白盒对抗性噪声生成器

设计理念：
  在 gen_anomaly.py 已有的三种噪声（随机替换、语义相似替换、对抗替换）基础上，
  增加两类专门针对新增检测模块的高阶噪声。两类新噪声与两个新模块一一对应，
  采用"白盒"策略——内联复制每个模块的检测逻辑，从而构造对该模块而言分数最高、
  但对基线 CCA（仅靠 BERT 重构得分）最难区分的异常三元组。

  ▸ Type 4: 逻辑违反噪声 (Logic Violation Noise)
    针对 EnhancedLogicScorer 的两条核心检测路径：
    (a) _check_reverse(h, r, t) = 1.0 当 (t, r, h) ∈ 图，且关系为反对称时 w_anti=1.0
    (b) _check_cycle(h, t)      = 1.0 当 t 存在直接出边指向 h，层级关系 w_cycle=0.8

    4a - 反对称反向注入 (antisymmetric-reverse injection):
         对 rev_ratio < 0.05 的反对称关系 r，找到 (a, r, b) ∈ 训练图，
         构造异常 (b, r, a)——反向三元组不在训练集，但反向边 (a, r, b) 已存在。
         → _check_reverse = 1.0, w_anti = 1.0 → 逻辑异常分接近最大值

    4b - 环路注入 (cycle-inducing injection):
         构造 (h, r, t_new)，要求训练图中存在同关系直接返回边 (t_new, r, h)。
         与 LearnableLogicScorer._check_cycle_violation（同关系 BFS depth=0）完全对齐：
             h ∈ rel_out_edges.get((t_new, r)) → 返回 1.0
         → w_cycle = 0.8（层级关系）

  ▸ Type 5: 语义社区噪声 (Semantic Community Noise)
    内联复制 EnhancedCommunityScorer(relational_kmeans) 的完整流程：
    ① 构建实体的 2×|R| 维关系频率特征向量（出边 + 入边）
    ② K-Means 聚类 → 语义社区（与 EnhancedCommunityScorer 相同的代码路径）
    ③ 对每个关系 r 构建社区转移矩阵 P_r[u,v]（带 Laplace 平滑）
    目标：生成三元组使 EnhancedCommunityScorer 的异常分 = 1 - P_r[u,v] 尽可能大

    5a - 零概率转移注入 (zero-probability transition):
         对关系 r，找到训练集中从未出现的社区对 (u_h, u_t)（原始计数为 0），
         选取 h ∈ comm(u_h), t_new ∈ comm(u_t)，构造 (h, r, t_new)。
         → P_r[u_h, u_t] = alpha/(n_i + K*alpha) ≈ 0（n_i >> K*alpha 时）→ 异常分 ≈ 1.0

    5b - 语义最远替换 (semantic-farthest swap):
         对具有强社区内偏好的关系（intra-community ratio > 0.5），
         将 tail 替换为与原 tail 社区特征中心余弦距离最大（最不相似）的社区的实体。
         → 最大化 P_r[u_h, u_t_new] 与 P_r[u_h, u_t_orig] 的差异 → 高异常分

噪声比例（默认）：
  - 随机替换         20%
  - 语义相似替换     15%
  - 对抗替换         15%
  - 逻辑违反 (4a+4b)  25%
  - 语义社区违反 (5a+5b)  25%

输出：mixture_anomaly_v6/<ratio*100>/
"""

import numpy as np
import random
import torch
import os
import json
from collections import defaultdict
from tqdm import tqdm
import argparse

from similarity_trainer import Similarity_Trainer


# ============================================================================
# Module A: 逻辑违反噪声生成器
# 精确复现 EnhancedLogicScorer 的评分机制，构造最高分异常
# ============================================================================

# Maximum attempts per triple in randomly_replaced to avoid infinite loops on
# near-saturated graphs (matches the 30-cap style in similarly_replaced methods).
_MAX_RANDOM_REPLACE_ATTEMPTS = 100

# Entity count above which community clustering switches to MiniBatchKMeans;
# must stay in sync with the threshold in enhanced_community_scorer.py.
_LARGE_GRAPH_THRESHOLD = 10_000
class LogicViolationGenerator:
    """
    通过分析训练图的逻辑结构，生成专门使 EnhancedLogicScorer 产生最高异常分的三元组。

    EnhancedLogicScorer 评分公式（直接引用原实现）：
        w_anti, w_cycle = _get_relation_weights(r)
        a_rev    = 1.0 if (t, r, h) in triple_set else 0.0
        a_cycle  = _check_cycle(h, t, max_depth=3)  # BFS 返回路径
        raw_score = w_anti * a_rev + w_cycle * a_cycle

    分类标准（与原实现一致）：
        rev_ratio < 0.05  → anti（反对称）: w_anti=1.0, w_cycle=0.6
        rev_ratio > 0.70  → sym（对称）:   w_anti=0.0, w_cycle=0.3
        else              → hier（层级）:   w_anti=0.5, w_cycle=0.8
    """

    def __init__(self, triples, triple_set, num_entity, num_relation, min_rel_count=10):
        self.triples = triples
        self.triple_set = triple_set  # set of (h_id, r_id, t_id)
        self.num_entity = num_entity
        self.num_relation = num_relation
        self.min_rel_count = max(int(min_rel_count), 1)

        # 基本图索引
        self.out_edges = defaultdict(set)   # entity → {entity, ...}
        self.hr2t = defaultdict(set)        # (h, r) → {t, ...}
        self.r2triples = defaultdict(list)  # r → [(h, r, t), ...]

        for h, r, t in triples:
            self.out_edges[h].add(t)
            self.hr2t[(h, r)].add(t)
            self.r2triples[r].append((h, r, t))

        # 分析关系属性（与 EnhancedLogicScorer._build_relation_profiles 逻辑一致）
        self.rel_profiles = self._analyze_relations()

        # 预计算 Type 4a 候选池：
        # reverse_pool[r] = [(b, a)] 其中 (a,r,b)∈图 且 (b,r,a)∉图
        self.reverse_pool = self._build_reverse_pool()

        # 预计算 Type 4b 候选池（同关系返回边）：
        # rel_returnees[(h, r)] = {entities e : (e, r, h) ∈ 训练图}
        # 即在关系 r 下，e 有一条直接出边指向 h。
        # 这与 LearnableLogicScorer._check_cycle_violation 使用的
        # rel_out_edges.get((t, r), set()) 完全一致（同关系 BFS depth=0）。
        self.rel_returnees: dict = defaultdict(set)
        for h_src, r_edge, t_dst in triples:
            # 边 (h_src, r_edge, t_dst)：在关系 r_edge 下，h_src 是 t_dst 的"前驱"
            self.rel_returnees[(t_dst, r_edge)].add(h_src)

        n_anti = sum(1 for p in self.rel_profiles.values() if p['type'] == 'anti')
        n_hier = sum(1 for p in self.rel_profiles.values() if p['type'] == 'hier')
        n_4a = sum(len(v) for v in self.reverse_pool.values())
        print(f"[LogicViolationGenerator] {num_relation} relations: "
              f"{n_anti} anti-symmetric, {n_hier} hierarchical")
        print(f"  Type 4a 候选池大小: {n_4a}")

    def _analyze_relations(self):
        """
        与 EnhancedLogicScorer._build_relation_profiles 逻辑保持一致
        """
        rel_count = defaultdict(int)
        rel_reverse_count = defaultdict(int)

        for h, r, t in self.triples:
            rel_count[r] += 1
            if (t, r, h) in self.triple_set:
                rel_reverse_count[r] += 1

        profiles = {}
        for r in range(self.num_relation):
            count = rel_count.get(r, 0)
            if count == 0:
                profiles[r] = {'type': 'hier', 'count': 0,
                                'rev_ratio': 0.0, 'w_anti': 0.5, 'w_cycle': 0.8}
                continue

            rev_ratio = rel_reverse_count[r] / count

            if rev_ratio < 0.05:
                rtype = 'anti'
            elif rev_ratio > 0.70:
                rtype = 'sym'
            else:
                rtype = 'hier'

            if count < self.min_rel_count:
                w_anti, w_cycle = 0.5, 0.5
            elif rtype == 'anti':
                w_anti, w_cycle = 1.0, 0.6
            elif rtype == 'sym':
                w_anti, w_cycle = 0.0, 0.3
            else:
                w_anti, w_cycle = 0.5, 0.8

            profiles[r] = {
                'type': rtype, 'count': count,
                'rev_ratio': rev_ratio,
                'w_anti': w_anti, 'w_cycle': w_cycle,
            }
        return profiles

    def _build_reverse_pool(self):
        """
        预计算 Type 4a 候选：
        对反对称关系 r 的每条 (a, r, b)，若 (b, r, a) ∉ 训练集，则
        (b, r, a) 就是一个合法的 4a 异常（反向边不存在，但反向的反向存在）。
        返回 {r: [(b, a), ...]}，表示可构造 anomaly=(b,r,a), selected=(a,r,b)
        """
        pool = defaultdict(list)
        for r, prof in self.rel_profiles.items():
            if prof['type'] != 'anti':
                continue
            for h, _, t in self.r2triples.get(r, []):
                # anomaly candidate: (t, r, h)
                # check: (t, r, h) not in training set
                if (t, r, h) not in self.triple_set and t != h:
                    pool[r].append((t, h))  # (new_h, new_t) for anomaly
        # 打乱顺序避免偏差
        for r in pool:
            random.shuffle(pool[r])
        return pool

    def generate_antisymmetric_reverse(self, num_target):
        """
        Type 4a: 反对称反向注入

        对反对称关系 r（rev_ratio < 0.05），找到 (a, r, b) ∈ 训练图，
        构造异常 (b, r, a)。此时：
          - _check_reverse(b, r, a) = 1.0（因为 (a, r, b) ∈ 图）
          - w_anti = 1.0（反对称关系）
          - 逻辑异常得分 ≈ 1.0（最高）

        对 CCA 的迷惑性：
          b 和 a 都是该关系 r 的合法参与者，BERT 描述也合法，
          仅方向错误，CCA 重构评分难以区分。
        """
        anomalies = []
        selected = []
        seen = set()

        # 收集所有候选并打乱
        all_candidates = []
        for r, pairs in self.reverse_pool.items():
            for new_h, new_t in pairs:
                all_candidates.append((r, new_h, new_t))
        random.shuffle(all_candidates)

        for r, new_h, new_t in all_candidates:
            if len(anomalies) >= num_target:
                break
            anomaly = (new_h, r, new_t)
            # 再次确认不在训练集
            if anomaly in self.triple_set or anomaly in seen:
                continue
            # selected triple = 被替换的原始三元组 (new_t, r, new_h) 即反向
            sel = (new_t, r, new_h)
            if sel not in self.triple_set:
                # fallback：从关系 r 的任意三元组选
                candidates_r = self.r2triples.get(r, [])
                if not candidates_r:
                    continue
                sel = random.choice(candidates_r)

            anomalies.append(anomaly)
            selected.append(sel)
            seen.add(anomaly)

        print(f"[LogicViolationGenerator] 4a antisym-reverse: "
              f"{len(anomalies)}/{num_target}")
        return selected[:num_target], anomalies[:num_target]

    def generate_cycle_inducing(self, num_target):
        """
        Type 4b: 环路注入（同关系）

        构造 (h, r, t_new) 使训练图中存在同关系直接返回边 (t_new, r, h)：
          - 即 h ∈ rel_returnees[(t_new, r)]，等价于 (t_new, r, h) ∈ 训练图
          - LearnableLogicScorer._check_cycle_violation: depth=0 直接命中：
              h in rel_out_edges.get((t_new, r), set()) → 返回 1.0
          - 层级关系 w_cycle = 0.8 → 得分 0.8

        与旧版（跨关系 direct_returnees）的区别：
          旧版对 LearnableLogicScorer 无效（仅对 EnhancedLogicScorer 有效）。
          此版只用同关系返回边，与两个 scorer 的 cycle 检测逻辑均对齐。

        对 CCA 的迷惑性：
          t_new 是图中真实存在的实体，h 也合法，仅引入了同关系的逻辑环，
          CCA 不检测环路，难以识别。

        选关系优先级：层级关系（w_cycle=0.8）> 反对称（w_cycle=0.6）> 对称
        """
        anomalies = []
        selected = []
        seen = set()

        # 优先使用层级关系
        hier_rels = [r for r, p in self.rel_profiles.items()
                     if p['type'] == 'hier' and p['count'] >= 5]
        anti_rels = [r for r, p in self.rel_profiles.items()
                     if p['type'] == 'anti' and p['count'] >= 5]
        all_rels = [r for r in range(self.num_relation)
                    if self.rel_profiles.get(r, {}).get('count', 0) >= 3]

        attempts = 0
        max_attempts = num_target * 60

        while len(anomalies) < num_target and attempts < max_attempts:
            attempts += 1

            # 按优先级选关系
            rnd = random.random()
            if hier_rels and rnd < 0.65:
                r = random.choice(hier_rels)
            elif anti_rels and rnd < 0.85:
                r = random.choice(anti_rels)
            elif all_rels:
                r = random.choice(all_rels)
            else:
                r = random.randint(0, self.num_relation - 1)

            triples_r = self.r2triples.get(r, [])
            if not triples_r:
                continue

            h, _, t = random.choice(triples_r)

            # 找 t_new 使得 (t_new, r, h) 在训练图中存在（同关系直接返回边）
            # rel_returnees[(h, r)] = {t_new : (t_new, r, h) ∈ 训练图}
            returnee_candidates = self.rel_returnees.get((h, r), set())
            valid = [e for e in returnee_candidates
                     if e != t and e != h
                     and (h, r, e) not in self.triple_set]

            if not valid:
                continue

            t_new = random.choice(list(valid))
            anomaly = (h, r, t_new)

            if anomaly in self.triple_set or anomaly in seen:
                continue

            anomalies.append(anomaly)
            selected.append((h, r, t))
            seen.add(anomaly)

        print(f"[LogicViolationGenerator] 4b cycle-inducing: "
              f"{len(anomalies)}/{num_target} (attempts={attempts})")
        return selected[:num_target], anomalies[:num_target]

    def generate(self, num_anomalies):
        """
        综合生成逻辑违反噪声：50% 4a（反对称反向）+ 50% 4b（环路注入）
        多生成 20% 以备去重后不够
        """
        n_a = int(num_anomalies * 0.5 * 1.2)
        n_b = int(num_anomalies * 0.5 * 1.2)

        sel_a, ano_a = self.generate_antisymmetric_reverse(n_a)
        sel_b, ano_b = self.generate_cycle_inducing(n_b)

        all_sel = sel_a + sel_b
        all_ano = ano_a + ano_b

        combined = list(zip(all_sel, all_ano))
        random.shuffle(combined)
        if not combined:
            return [], []
        all_sel, all_ano = zip(*combined)
        return list(all_sel)[:num_anomalies], list(all_ano)[:num_anomalies]


# ============================================================================
# Module B: 语义社区噪声生成器
# 内联复制 EnhancedCommunityScorer(relational_kmeans) 的完整检测逻辑
# ============================================================================
class SemanticCommunityGenerator:
    """
    完整复制 EnhancedCommunityScorer(community_method='relational_kmeans') 的
    社区划分与评分流程，构造使该评分器产生最高异常分的三元组。

    EnhancedCommunityScorer 评分机制：
        entity2comm = K-Means(特征向量 [出边关系分布 | 入边关系分布])
        Pr[r][u, v]  = 训练集中关系 r 的社区转移概率（带 Laplace 平滑）
        score(h,r,t) = 1 - Pr[r][entity2comm[h], entity2comm[t]]

    两类噪声策略：
        5a: 构造 P_r[u,v] = 0 的"从未被观测"的社区对之间的三元组
            → 异常分 = 1 - alpha/(alpha * K²) ≈ 1 - 1/K² ≈ 0.996
        5b: 对社区内偏好强的关系，把 tail 替换为语义中心最远的社区的实体
            → 最大化 Pr[u_h, u_t_new] 与正常转移的差异
    """

    def __init__(self, triples, triple_set, num_entity, num_relation,
                 n_communities=16, alpha_smooth=0.1, min_rel_count=10,
                 random_state=42):
        self.triples = triples
        self.triple_set = triple_set
        self.num_entity = num_entity
        self.num_relation = num_relation
        self.n_communities = n_communities
        self.alpha_smooth = alpha_smooth
        self.min_rel_count = min_rel_count

        # 辅助索引
        self.r2triples = defaultdict(list)
        self.hr2t = defaultdict(set)
        for h, r, t in triples:
            self.r2triples[r].append((h, r, t))
            self.hr2t[(h, r)].add(t)

        # Step 1: K-Means 语义社区划分（与 EnhancedCommunityScorer 完全一致）
        print("[SemanticCommunityGenerator] Step1: 构建 K-Means 语义社区...")
        self.entity2comm, self.features = self._build_kmeans_communities(random_state)

        # Step 2: 构建关系条件化转移矩阵 Pr[r][u,v]
        print("[SemanticCommunityGenerator] Step2: 构建关系转移矩阵...")
        self.Pr, self.rel_count = self._build_transition_matrices()

        # Step 3: 全局转移矩阵（低频关系回退）
        self.P_global = self._build_global_matrix()

        # Step 4: 社区 → 实体列表
        self.comm2entities = defaultdict(list)
        for e, c in self.entity2comm.items():
            self.comm2entities[c].append(e)

        # Step 5: 分析关系的社区内偏好
        self.rel_intra_ratio = self._analyze_intra_ratio()

        # Step 6: 预计算各社区特征中心（用于 5b 距离计算）
        self.comm_centers = self._compute_comm_centers()

        # Step 7: 预计算 5a 候选：每个关系的"零转移"社区对
        self.zero_trans_pairs = self._find_zero_transition_pairs()

        n_strong = sum(1 for v in self.rel_intra_ratio.values() if v > 0.5)
        n_zero = sum(len(v) for v in self.zero_trans_pairs.values())
        print(f"[SemanticCommunityGenerator] 初始化完成 — "
              f"社区数={len(set(self.entity2comm.values()))}, "
              f"强偏好关系={n_strong}, 零转移对总数={n_zero}")

    # ------------------------------------------------------------------
    # 社区划分（与 EnhancedCommunityScorer._build_communities_relational_kmeans 一致）
    # ------------------------------------------------------------------
    def _build_kmeans_communities(self, random_state):
        """
        构建 2*|R| 维关系频率特征向量后进行 K-Means 聚类。
        特征[i, r]         = 实体 i 作为头实体参与关系 r 的次数（L2归一化后）
        特征[i, |R|+r]     = 实体 i 作为尾实体参与关系 r 的次数（L2归一化后）
        """
        try:
            from sklearn.cluster import KMeans, MiniBatchKMeans
            from sklearn.preprocessing import normalize
        except ImportError:
            print("[SemanticCommunityGenerator] scikit-learn 未安装，使用度数分桶回退")
            return self._fallback_degree_bucket()

        features = np.zeros((self.num_entity, 2 * self.num_relation), dtype=np.float32)
        for h, r, t in self.triples:
            if r < self.num_relation:
                if h < self.num_entity:
                    features[h, r] += 1.0
                if t < self.num_entity:
                    features[t, self.num_relation + r] += 1.0

        features = normalize(features, norm='l2')


        n_clusters = min(self.n_communities, self.num_entity)
        if self.num_entity > _LARGE_GRAPH_THRESHOLD:
            km = MiniBatchKMeans(n_clusters=n_clusters, random_state=random_state,
                                 batch_size=2048, n_init=3, max_iter=300)
        else:
            km = KMeans(n_clusters=n_clusters, random_state=random_state,
                        n_init=10, max_iter=300)

        labels = km.fit_predict(features)
        entity2comm = {e: int(labels[e]) for e in range(self.num_entity)}
        return entity2comm, features

    def _fallback_degree_bucket(self):
        """K-Means 不可用时的度数分桶回退"""
        deg = defaultdict(int)
        for h, r, t in self.triples:
            deg[h] += 1
            deg[t] += 1
        sorted_ents = sorted(range(self.num_entity), key=lambda e: deg.get(e, 0))
        bucket = max(1, self.num_entity // self.n_communities)
        entity2comm = {e: min(i // bucket, self.n_communities - 1)
                       for i, e in enumerate(sorted_ents)}
        features = np.zeros((self.num_entity, 1), dtype=np.float32)
        return entity2comm, features

    # ------------------------------------------------------------------
    # 转移矩阵（与 EnhancedCommunityScorer._build_transition_matrices 一致）
    # ------------------------------------------------------------------
    def _build_transition_matrices(self):
        K = self.n_communities
        Pr = {}
        rel_count = defaultdict(int)

        for r in range(self.num_relation):
            Pr[r] = np.zeros((K, K), dtype=np.float32)

        for h, r, t in self.triples:
            u = self.entity2comm.get(h, 0)
            v = self.entity2comm.get(t, 0)
            if r < self.num_relation:
                Pr[r][u, v] += 1.0
                rel_count[r] += 1

        for r in range(self.num_relation):
            mat = Pr[r] + self.alpha_smooth
            row_sum = mat.sum(axis=1, keepdims=True)
            row_sum = np.where(row_sum < 1e-8, 1.0, row_sum)
            Pr[r] = mat / row_sum

        return Pr, rel_count

    def _build_global_matrix(self):
        K = self.n_communities
        P = np.zeros((K, K), dtype=np.float32)
        for h, r, t in self.triples:
            u = self.entity2comm.get(h, 0)
            v = self.entity2comm.get(t, 0)
            P[u, v] += 1.0
        P = P + self.alpha_smooth
        row_sum = P.sum(axis=1, keepdims=True)
        row_sum = np.where(row_sum < 1e-8, 1.0, row_sum)
        return P / row_sum

    def get_trans_prob(self, r, u, v):
        """与 EnhancedCommunityScorer._get_transition_prob 逻辑完全一致"""
        if self.rel_count.get(r, 0) < self.min_rel_count:
            return float(self.P_global[u, v])
        return float(self.Pr[r][u, v])

    # ------------------------------------------------------------------
    # 辅助分析
    # ------------------------------------------------------------------
    def _analyze_intra_ratio(self):
        """计算每个关系的社区内转移比例（intra-community ratio）"""
        ratios = {}
        for r in range(self.num_relation):
            triples_r = self.r2triples.get(r, [])
            if not triples_r:
                ratios[r] = 0.0
                continue
            intra = sum(1 for h, _, t in triples_r
                        if self.entity2comm.get(h, -1) == self.entity2comm.get(t, -2))
            ratios[r] = intra / len(triples_r)
        return ratios

    def _compute_comm_centers(self):
        """计算各社区特征中心向量（L2归一化）"""
        centers = {}
        for c in range(self.n_communities):
            ents = self.comm2entities.get(c, [])
            if not ents:
                continue
            if self.features is not None and self.features.shape[1] > 1:
                center = self.features[ents].mean(axis=0)
                norm = np.linalg.norm(center)
                if norm > 1e-8:
                    center = center / norm
                centers[c] = center
        return centers

    def _comm_cosine_similarity(self, c1, c2):
        """两个社区中心的余弦相似度"""
        if c1 not in self.comm_centers or c2 not in self.comm_centers:
            return 0.5  # 未知时返回中间值
        return float(self.comm_centers[c1] @ self.comm_centers[c2])

    def _find_zero_transition_pairs(self):
        """
        预计算 Type 5a 候选：
        对每个关系 r，找到训练集中从未出现的社区对 (u_h, u_t)（原始计数为 0）。
        条件：u_h 必须是关系 r 下头实体实际出现过的社区（否则无法选到合法 head）
        """
        zero_pairs = {}
        for r in range(self.num_relation):
            if self.rel_count.get(r, 0) < self.min_rel_count:
                continue

            # 原始计数矩阵（不含平滑）
            count_matrix = np.zeros((self.n_communities, self.n_communities), dtype=np.int32)
            head_comms_used = set()
            for h, _, t in self.r2triples.get(r, []):
                u = self.entity2comm.get(h, 0)
                v = self.entity2comm.get(t, 0)
                count_matrix[u, v] += 1
                head_comms_used.add(u)

            pairs = []
            for u in head_comms_used:
                for v in range(self.n_communities):
                    if count_matrix[u, v] == 0 and self.comm2entities.get(v):
                        pairs.append((u, v))

            if pairs:
                random.shuffle(pairs)
                zero_pairs[r] = pairs

        return zero_pairs

    # ------------------------------------------------------------------
    # Type 5a: 零概率转移注入
    # ------------------------------------------------------------------
    def generate_zero_prob_transition(self, num_target):
        """
        Type 5a: 零概率转移注入

        对关系 r，找到训练集中从未观测到的社区对 (u_h, u_t)，
        选 h ∈ comm(u_h)（且 h 在关系 r 下有出边），
        选 t_new ∈ comm(u_t)，构造异常 (h, r, t_new)。

        EnhancedCommunityScorer 评分：
            对于原始计数为 0 的社区对 (u_h, u_t)，行归一化后：
            P_r[u_h, u_t] = alpha / (n_i + K * alpha)
            其中 n_i 为社区 u_h 的出边总数，alpha 为 Laplace 平滑系数。
            当 n_i >> K * alpha 时，P_r ≈ alpha/n_i ≈ 0（趋近于零）
            → 异常分 = 1 - P_r[u_h, u_t] ≈ 1.0（接近最大值）

        对 CCA 的迷惑性：
            h 和 t_new 都是真实图中的实体，BERT 文本描述合法；
            仅社区组合从未在关系 r 下被观测，CCA 无法通过重构区分。
        """
        anomalies = []
        selected = []
        seen = set()

        eligible_rels = list(self.zero_trans_pairs.keys())
        if not eligible_rels:
            print("[SemanticCommunityGenerator] 5a: 没有找到零转移候选关系")
            return selected, anomalies

        attempts = 0
        max_attempts = num_target * 60

        while len(anomalies) < num_target and attempts < max_attempts:
            attempts += 1

            r = random.choice(eligible_rels)
            pairs = self.zero_trans_pairs[r]
            if not pairs:
                continue
            u_h, u_t = random.choice(pairs)

            # 找 u_h 社区中参与了关系 r 的 head 实体
            head_pool = [h for h in self.comm2entities.get(u_h, [])
                         if self.hr2t.get((h, r))]
            if not head_pool:
                continue
            h = random.choice(head_pool)

            # 找 u_t 社区中不在 h 的现有 tail 集合里的实体
            existing = self.hr2t.get((h, r), set())
            tail_pool = [e for e in self.comm2entities.get(u_t, [])
                         if e not in existing and e != h
                         and (h, r, e) not in self.triple_set]
            if not tail_pool:
                continue
            t_new = random.choice(tail_pool)
            anomaly = (h, r, t_new)

            if anomaly in self.triple_set or anomaly in seen:
                continue

            # selected：h 在关系 r 下的某条正常出边
            sel_tails = list(existing)
            if not sel_tails:
                continue
            sel = (h, r, random.choice(sel_tails))

            anomalies.append(anomaly)
            selected.append(sel)
            seen.add(anomaly)

        print(f"[SemanticCommunityGenerator] 5a zero-prob-trans: "
              f"{len(anomalies)}/{num_target} (attempts={attempts})")
        return selected[:num_target], anomalies[:num_target]

    # ------------------------------------------------------------------
    # Type 5b: 语义最远替换
    # ------------------------------------------------------------------
    def generate_semantic_farthest_swap(self, num_target):
        """
        Type 5b: 语义最远替换

        对具有强社区内偏好的关系 r（intra-community ratio > 0.5），
        将三元组 (h, r, t) 的 tail 替换为"语义中心距 t 所在社区最远"的社区实体。

        实现：
          1. 计算候选目标社区 c_far = argmin_{c} cosine(comm_center[t_comm], comm_center[c])
          2. 从 c_far 中选取 t_new，且 t_new ≠ 现有 tail

        EnhancedCommunityScorer 评分：
            P_r[u_h, u_t_new] << P_r[u_h, u_t_orig]（最近 vs 最远社区）
            → 异常分明显高于正常三元组

        对 CCA 的迷惑性：
            t_new 同样是真实实体（合法文本），仅语义角色（类型）不符；
            CCA 检测不到跨语义类别的类型违反。
        """
        # 选择具有强社区内偏好的关系（放宽到 > 0.4 保证候选量）
        strong_rels = [r for r, ratio in self.rel_intra_ratio.items()
                       if ratio > 0.5 and self.rel_count.get(r, 0) >= self.min_rel_count]
        if not strong_rels:
            strong_rels = [r for r, ratio in self.rel_intra_ratio.items()
                           if ratio > 0.3 and self.rel_count.get(r, 0) >= self.min_rel_count]
        if not strong_rels:
            strong_rels = [r for r in range(self.num_relation)
                           if self.rel_count.get(r, 0) >= self.min_rel_count]

        anomalies = []
        selected = []
        seen = set()
        attempts = 0
        max_attempts = num_target * 60

        while len(anomalies) < num_target and attempts < max_attempts:
            attempts += 1

            if not strong_rels:
                break
            r = random.choice(strong_rels)
            triples_r = self.r2triples.get(r, [])
            if not triples_r:
                continue

            h, _, t = random.choice(triples_r)
            t_comm = self.entity2comm.get(t, 0)
            h_comm = self.entity2comm.get(h, 0)

            # 找与 t_comm 语义中心余弦相似度最低的社区（即最远）
            # 排除 t_comm 本身和没有实体的社区
            all_other_comms = [c for c in range(self.n_communities)
                               if c != t_comm and self.comm2entities.get(c)]
            if not all_other_comms:
                continue

            # 按与 t_comm 的相似度升序（最不相似排前面）
            sorted_comms = sorted(all_other_comms,
                                  key=lambda c: self._comm_cosine_similarity(t_comm, c))

            # 取最远的 25% 社区（不少于 1 个），从中随机选一个增加多样性
            top_k = max(1, len(sorted_comms) // 4)
            target_comm = random.choice(sorted_comms[:top_k])

            existing = self.hr2t.get((h, r), set())
            tail_pool = [e for e in self.comm2entities.get(target_comm, [])
                         if e not in existing and e != h
                         and (h, r, e) not in self.triple_set]
            if not tail_pool:
                continue

            t_new = random.choice(tail_pool)
            anomaly = (h, r, t_new)

            if anomaly in self.triple_set or anomaly in seen:
                continue

            anomalies.append(anomaly)
            selected.append((h, r, t))
            seen.add(anomaly)

        print(f"[SemanticCommunityGenerator] 5b semantic-farthest: "
              f"{len(anomalies)}/{num_target} (attempts={attempts})")
        return selected[:num_target], anomalies[:num_target]

    def generate(self, num_anomalies):
        """
        综合生成语义社区噪声：50% 5a（零概率转移）+ 50% 5b（语义最远替换）
        """
        n_a = int(num_anomalies * 0.5 * 1.2)
        n_b = int(num_anomalies * 0.5 * 1.2)

        sel_a, ano_a = self.generate_zero_prob_transition(n_a)
        sel_b, ano_b = self.generate_semantic_farthest_swap(n_b)

        all_sel = sel_a + sel_b
        all_ano = ano_a + ano_b
        combined = list(zip(all_sel, all_ano))
        random.shuffle(combined)
        if not combined:
            return [], []
        all_sel, all_ano = zip(*combined)
        return list(all_sel)[:num_anomalies], list(all_ano)[:num_anomalies]


# ============================================================================
# 主类：异常生成器 V5
# ============================================================================
class Anomaly_Generator_V6:
    """
    异常生成器 V5

    在 gen_anomaly.py 的三种原始噪声基础上，增加两类针对新增检测模块的高阶噪声：
      Type 1: 随机替换         (20%)   —— 继承自原始 gen_anomaly.py
      Type 2: BERT 语义相似替换  (15%)  —— 继承自原始 gen_anomaly.py
      Type 3: TransE 对抗替换    (15%)  —— 继承自原始 gen_anomaly.py
      Type 4: 逻辑违反噪声       (25%)  —— 针对 EnhancedLogicScorer
      Type 5: 语义社区噪声       (25%)  —— 针对 EnhancedCommunityScorer
    """

    def __init__(self, config):
        self.data_path = config['dataset_path']
        self.dataset_name = config['dataset']
        self.anomaly_ratio = config['anomaly_ratio']
        self.model_path = config['model_path']
        self.device = config['device']
        self.task = config['task']
        self.config = config

        self.ent2id = {}
        self.id2ent = {}
        self.rel2id = {}
        self.id2rel = {}
        self.r2h_set = {}
        self.r2t_set = {}
        self.r2num = {}
        self.e2num = {}
        self.e2neighbor = {}

        # 读取数据
        self.entities, self.relations = self.read_support()
        print(f"Number of entities: {len(self.entities)}; "
              f"Number of relations: {len(self.relations)}")

        self.lines = self.read_lines()
        self.num_entity = len(self.id2ent)
        self.num_relation = len(self.rel2id)
        self.triples = self.lines['train']
        self.num_original_triples = len(self.triples)

        self.triple_ori_set = set(self.triples)
        self.triple_all_set = set(
            self.lines.get('train', [])
            + self.lines.get('dev', [])
            + self.lines.get('test', [])
        )
        self.num_anomalies = int(
            (self.anomaly_ratio * self.num_original_triples) / (1 - self.anomaly_ratio)
        )

        # ----------------------------------------------------------------
        # 初始化两个增强分析器
        # ----------------------------------------------------------------
        print("\n" + "=" * 60)
        print("初始化 V5 增强噪声生成模块...")
        print("=" * 60)

        train_triples = self.lines.get('train', [])
        # full_triple_set spans all splits so we never emit a triple that
        # already exists anywhere in the KG (avoids false-positive anomalies).
        full_triple_set = set(
            train_triples
            + self.lines.get('dev', [])
            + self.lines.get('test', [])
        )

        print("\n[步骤 1/2] 初始化逻辑违反生成器...")
        # Only train triples are used for graph structure analysis — dev/test
        # edges must not influence which anomalies are injected into training data.
        self.logic_gen = LogicViolationGenerator(
            triples=train_triples,
            triple_set=full_triple_set,
            num_entity=self.num_entity,
            num_relation=self.num_relation,
            min_rel_count=config.get('min_rel_count', 10),
        )

        print("\n[步骤 2/2] 初始化语义社区生成器...")
        self.community_gen = SemanticCommunityGenerator(
            triples=train_triples,  # 仅用训练集构建社区（防止 data leakage）
            triple_set=full_triple_set,
            num_entity=self.num_entity,
            num_relation=self.num_relation,
            n_communities=config.get('n_communities', 16),
            alpha_smooth=config.get('alpha_smooth', 0.1),
            min_rel_count=config.get('min_rel_count', 10),
        )

        print("=" * 60 + "\n")

        # 生成异常
        self.selected_triples, self.anomalies, self.anomaly_types = self.inject_anomaly()
        self.calculate_distribution()
        self.output()

    # ------------------------------------------------------------------
    # 核心：inject_anomaly
    # ------------------------------------------------------------------
    def inject_anomaly(self):
        """
        注入五类噪声，按照设计比例分配：
          随机替换    20%
          语义相似    15%
          对抗替换    15%
          逻辑违反    25%（4a 反对称反向 + 4b 环路注入各半）
          语义社区    25%（5a 零概率转移 + 5b 语义最远替换各半）
        """
        print("\n" + "=" * 60)
        print("开始注入异常 (V5)")
        print("比例: 随机20% | 相似15% | 对抗15% | 逻辑25% | 社区25%")
        print("=" * 60)

        original_triples = self.triples
        factor = 1.25  # 多生成 25%，确保去重后数量足够

        num_random     = int(self.num_anomalies * 0.20 * factor)
        num_similar    = int(self.num_anomalies * 0.15 * factor)
        num_adversarial= int(self.num_anomalies * 0.15 * factor)
        num_logic      = int(self.num_anomalies * 0.25 * factor)
        num_community  = int(self.num_anomalies * 0.25 * factor)

        # ---- Type 1: 随机替换 ----
        print(f"\n[1/5] 生成随机替换异常 (目标: {int(self.num_anomalies * 0.20)})")
        idx = random.sample(range(self.num_original_triples),
                            min(num_random, self.num_original_triples))
        sel1 = [original_triples[i] for i in idx]
        ano1 = self.randomly_replaced(sel1)
        print(f"      生成 {len(ano1)} 个")

        # ---- Type 2: BERT 语义相似替换 ----
        print(f"\n[2/5] 生成 BERT 语义相似替换异常 (目标: {int(self.num_anomalies * 0.15)})")
        idx = random.sample(range(self.num_original_triples),
                            min(num_similar, self.num_original_triples))
        sel2 = [original_triples[i] for i in idx]
        sel2, ano2 = self.similarly_bert_replaced(sel2)
        print(f"      生成 {len(ano2)} 个")

        # ---- Type 3: TransE 对抗替换 ----
        print(f"\n[3/5] 生成 TransE 对抗替换异常 (目标: {int(self.num_anomalies * 0.15)})")
        sel3, ano3 = self.adversarial_replaced(num_adversarial)
        print(f"      生成 {len(ano3)} 个")

        # ---- Type 4: 逻辑违反噪声 ----
        print(f"\n[4/5] 生成逻辑违反噪声 (目标: {int(self.num_anomalies * 0.25)})")
        sel4, ano4 = self.logic_gen.generate(num_logic)
        print(f"      生成 {len(ano4)} 个")

        # ---- Type 5: 语义社区噪声 ----
        print(f"\n[5/5] 生成语义社区噪声 (目标: {int(self.num_anomalies * 0.25)})")
        sel5, ano5 = self.community_gen.generate(num_community)
        print(f"      生成 {len(ano5)} 个")

        # ---- 合并 & 去重 ----
        target_counts = {
            'random':             int(self.num_anomalies * 0.20),
            'similar_bert':       int(self.num_anomalies * 0.15),
            'adversarial':        int(self.num_anomalies * 0.15),
            'logic_violation':    int(self.num_anomalies * 0.25),
            'community_violation':int(self.num_anomalies * 0.25),
        }
        type_data = [
            (sel1, ano1, 'random'),
            (sel2, ano2, 'similar_bert'),
            (sel3, ano3, 'adversarial'),
            (sel4, ano4, 'logic_violation'),
            (sel5, ano5, 'community_violation'),
        ]

        print("\n合并所有异常并去重...")
        seen = set()
        final_sel = []
        final_ano = []
        final_types = []

        # Pass 1: fill each type up to its proportional target
        # Keep a residual pool of unused (sel, ano, type) for backfill
        residual: list = []
        for sel_list, ano_list, atype in type_data:
            target = target_counts[atype]
            count = 0
            indices = list(range(len(ano_list)))
            random.shuffle(indices)
            for i in indices:
                if i >= len(ano_list) or i >= len(sel_list):
                    continue
                anomaly = ano_list[i]
                if anomaly in seen or anomaly in self.triple_all_set:
                    continue
                if count < target:
                    seen.add(anomaly)
                    final_ano.append(anomaly)
                    final_sel.append(sel_list[i])
                    final_types.append(atype)
                    count += 1
                else:
                    # surplus — save for backfill
                    residual.append((sel_list[i], anomaly, atype))

        # Pass 2: backfill from surplus if total fell short of num_anomalies
        if len(final_ano) < self.num_anomalies:
            random.shuffle(residual)
            for sel_tri, anomaly, atype in residual:
                if len(final_ano) >= self.num_anomalies:
                    break
                if anomaly not in seen and anomaly not in self.triple_all_set:
                    seen.add(anomaly)
                    final_ano.append(anomaly)
                    final_sel.append(sel_tri)
                    final_types.append(atype)

        combined = list(zip(final_sel, final_ano, final_types))
        random.shuffle(combined)
        if combined:
            final_sel, final_ano, final_types = zip(*combined)
            final_sel   = list(final_sel)
            final_ano   = list(final_ano)
            final_types = list(final_types)
        else:
            final_sel = final_ano = final_types = []

        self._print_stats(final_types)
        return (final_sel[:self.num_anomalies],
                final_ano[:self.num_anomalies],
                final_types[:self.num_anomalies])

    def _print_stats(self, anomaly_types):
        print("\n" + "=" * 60)
        print("异常生成完成! 各类型统计:")
        print("=" * 60)
        cnt = defaultdict(int)
        for t in anomaly_types:
            cnt[t] += 1
        total = max(len(anomaly_types), 1)
        for k in ['random', 'similar_bert', 'adversarial',
                  'logic_violation', 'community_violation']:
            n = cnt[k]
            print(f"  {k:28s}: {n:5d}  ({n/total*100:5.1f}%)")
        print(f"  {'TOTAL':28s}: {total:5d}")
        print("=" * 60 + "\n")

    # ------------------------------------------------------------------
    # 继承自 gen_anomaly.py 的原始三类噪声
    # ------------------------------------------------------------------
    def adversarial_replaced(self, num_anomalies):
        trainer = Similarity_Trainer(
            3, self.triples, self.config,
            self.id2ent, self.id2rel, self.ent2id, self.rel2id,
            self.entities, self.relations
        )
        selected_triples, anomaly_triples = trainer.adversarial_train(num_anomalies)
        selected = list(zip(selected_triples, anomaly_triples))
        random.shuffle(selected)
        selected_triples = [s[0] for s in selected]
        anomaly_triples  = [s[1] for s in selected]
        return selected_triples, anomaly_triples

    def randomly_replaced(self, correct_triples):
        anomaly_set = []
        for head, rel, tail in correct_triples:
            replace_pos = random.randint(0, 2)
            anomaly = None
            attempts = 0
            while (anomaly in self.triple_all_set or anomaly is None) and attempts < _MAX_RANDOM_REPLACE_ATTEMPTS:
                attempts += 1
                new_head, new_relation, new_tail = head, rel, tail
                if replace_pos == 0:
                    new_head = random.randint(0, self.num_entity - 1)
                elif replace_pos == 1:
                    new_relation = random.randint(0, self.num_relation - 1)
                else:
                    new_tail = random.randint(0, self.num_entity - 1)
                anomaly = (new_head, new_relation, new_tail)
            if anomaly is not None and anomaly not in self.triple_all_set:
                anomaly_set.append(anomaly)
        return anomaly_set

    def similarly_bert_replaced(self, selected_triples):
        # 如果关系候选数量过大（内存溢出风险），切换到简单随机替换
        max_rel_size = 0
        if self.r2h_set:
            max_rel_size = max(max_rel_size,
                               max((len(v) for v in self.r2h_set.values()), default=0))
        if self.r2t_set:
            max_rel_size = max(max_rel_size,
                               max((len(v) for v in self.r2t_set.values()), default=0))

        if max_rel_size > 2500:
            print(f"[Info] 关系最大候选数={max_rel_size}，跳过全矩阵相似度，使用随机相似替换")
            return self._similarly_replaced_random(selected_triples)

        try:
            trainer = Similarity_Trainer(
                2, self.triples, self.config,
                self.id2ent, self.id2rel, self.ent2id, self.rel2id,
                self.entities, self.relations,
                self.r2h_set, self.r2t_set
            )
            r2h_sim, r2t_sim = trainer.get_similar_result()
            return self._similarly_replaced(selected_triples, r2h_sim, r2t_sim)
        except Exception as exc:
            print(f"[Warning] BERT 相似替换失败({exc})，回退到随机相似替换")
            return self._similarly_replaced_random(selected_triples)

    def _similarly_replaced(self, correct_triples, r2h_sim=None, r2t_sim=None):
        neg = []
        new_sel = []
        for head, rel, tail in tqdm(correct_triples):
            head_list = self.r2h_set.get(rel, [])
            tail_list = self.r2t_set.get(rel, [])
            if not head_list or not tail_list:
                continue
            if self.id2ent.get(head) not in head_list or self.id2ent.get(tail) not in tail_list:
                continue
            head_pos = head_list.index(self.id2ent[head])
            tail_pos = tail_list.index(self.id2ent[tail])
            anomaly = None
            count = 0
            while anomaly in self.triple_all_set or anomaly is None:
                count += 1
                if count >= 30:
                    anomaly = None
                    break
                if len(head_list) == 1:
                    replaced = 1
                elif len(tail_list) == 1:
                    replaced = 0
                else:
                    replaced = random.randint(0, 1)
                new_head, new_tail = head, tail
                if replaced == 0:
                    prob = r2h_sim[rel][head_pos]
                    idx = random.choices(range(len(head_list)), weights=prob, k=1)[0]
                    new_head = int(self.get_add_ent_id(head_list[idx], False))
                else:
                    prob = r2t_sim[rel][tail_pos]
                    idx = random.choices(range(len(tail_list)), weights=prob, k=1)[0]
                    new_tail = int(self.get_add_ent_id(tail_list[idx], False))
                anomaly = (new_head, rel, new_tail)
            if anomaly is not None:
                neg.append(anomaly)
                new_sel.append((head, rel, tail))
        return new_sel, neg

    def _similarly_replaced_random(self, correct_triples):
        """BERT 不可用时的随机相似替换回退（只替换同关系内实体）"""
        neg = []
        new_sel = []
        for head, rel, tail in correct_triples:
            head_list = self.r2h_set.get(rel, [])
            tail_list = self.r2t_set.get(rel, [])
            if not head_list or not tail_list:
                continue
            anomaly = None
            count = 0
            while anomaly in self.triple_all_set or anomaly is None:
                count += 1
                if count >= 30:
                    anomaly = None
                    break
                if len(head_list) == 1:
                    replaced = 1
                elif len(tail_list) == 1:
                    replaced = 0
                else:
                    replaced = random.randint(0, 1)
                new_head, new_tail = head, tail
                if replaced == 0:
                    new_ent = random.choice(head_list)
                    new_head = int(self.get_add_ent_id(new_ent, False))
                else:
                    new_ent = random.choice(tail_list)
                    new_tail = int(self.get_add_ent_id(new_ent, False))
                anomaly = (new_head, rel, new_tail)
            if anomaly is not None:
                neg.append(anomaly)
                new_sel.append((head, rel, tail))
        return new_sel, neg

    # ------------------------------------------------------------------
    # 数据读取（与 gen_anomaly_v2.py 保持一致）
    # ------------------------------------------------------------------
    def read_support(self):
        entity_path = os.path.join(self.data_path, 'support', 'entity.json')
        entities = json.load(open(entity_path, 'r', encoding='utf-8'))
        for idx, e in enumerate(entities):
            raw_name = entities[e]['name']
            desc = entities[e]['desc']
            entities[e] = {
                'token_id': idx,
                'name': f'[E_{idx}]',
                'desc': desc,
                'raw_name': raw_name,
            }

        relation_path = os.path.join(self.data_path, 'support', 'relation.json')
        relations = json.load(open(relation_path, 'r', encoding='utf-8'))
        for idx, r in enumerate(relations):
            name = relations[r]['name']
            relations[r] = {
                'sep1': f'[R_{idx}_SEP1]', 'sep2': f'[R_{idx}_SEP2]',
                'sep3': f'[R_{idx}_SEP3]', 'sep4': f'[R_{idx}_SEP4]',
                'sep5': f'[R_{idx}_SEP5]',
                'name': name,
            }
        return entities, relations

    def read_lines(self):
        lines = {}
        for split in ['train', 'dev', 'test']:
            triples = []
            fpath = os.path.join(self.data_path, split + '.txt')
            with open(fpath, 'r', encoding='utf-8') as f:
                for line in f:
                    h, r, t = line.strip().split('\t')
                    h_id = self.get_add_ent_id(h)
                    r_id = self.get_add_rel_id(r)
                    t_id = self.get_add_ent_id(t)
                    triples.append((h_id, r_id, t_id))

                    if split == 'train':
                        if r_id not in self.r2h_set:
                            self.r2h_set[r_id] = []
                            self.r2t_set[r_id] = []
                        if h not in self.r2h_set[r_id]:
                            self.r2h_set[r_id].append(h)
                        if t not in self.r2t_set[r_id]:
                            self.r2t_set[r_id].append(t)

                    # 邻居索引
                    self.e2neighbor.setdefault(h_id, set()).add(t_id)
                    self.e2neighbor.setdefault(t_id, set()).add(h_id)

                    # 频次统计
                    self.r2num[r_id] = self.r2num.get(r_id, 0) + 1
                    self.e2num[h_id] = self.e2num.get(h_id, 0) + 1
                    self.e2num[t_id] = self.e2num.get(t_id, 0) + 1
            lines[split] = triples
        return lines

    def get_add_ent_id(self, ent, add=True):
        if ent in self.ent2id:
            return self.ent2id[ent]
        if add:
            eid = len(self.ent2id)
            self.ent2id[ent] = eid
            self.id2ent[eid] = ent
            return eid
        return -1

    def get_add_rel_id(self, rel):
        if rel in self.rel2id:
            return self.rel2id[rel]
        rid = len(self.rel2id)
        self.rel2id[rel] = rid
        self.id2rel[rid] = rel
        return rid

    def calculate_distribution(self) -> dict:
        """Return frequency-bucket histograms for relations and entities."""
        n2rel: dict = {}
        for k, v in self.r2num.items():
            n2rel[v] = n2rel.get(v, 0) + 1
        n2ent: dict = {}
        for k, v in self.e2num.items():
            n2ent[v] = n2ent.get(v, 0) + 1
        return {'n2rel': n2rel, 'n2ent': n2ent}

    # ------------------------------------------------------------------
    # 输出
    # ------------------------------------------------------------------
    def output(self):
        """
        输出生成的数据集到 mixture_anomaly_v6/<ratio*100>/
        文件：
          anomaly_triples.txt  — 异常三元组（字符串格式）
          selected_triples.txt — 对应的原始三元组
          anomaly_types.txt    — 每条异常的类型标签
          train_mixed.txt      — 正常 + 异常混合训练集（带标签 0/1）
          stats.json           — 统计信息
        """
        ratio_pct = int(self.anomaly_ratio * 100)
        output_dir = os.path.join(self.data_path, 'mixture_anomaly_v6', str(ratio_pct))
        os.makedirs(output_dir, exist_ok=True)
        print(f"\n输出目录: {output_dir}")

        # anomaly_triples.txt
        with open(os.path.join(output_dir, 'anomaly_triples.txt'), 'w', encoding='utf-8') as f:
            for h, r, t in self.anomalies:
                f.write(f"{self.id2ent[h]}\t{self.id2rel[r]}\t{self.id2ent[t]}\n")

        # selected_triples.txt
        with open(os.path.join(output_dir, 'selected_triples.txt'), 'w', encoding='utf-8') as f:
            for h, r, t in self.selected_triples:
                f.write(f"{self.id2ent[h]}\t{self.id2rel[r]}\t{self.id2ent[t]}\n")

        # anomaly_types.txt
        with open(os.path.join(output_dir, 'anomaly_types.txt'), 'w', encoding='utf-8') as f:
            for t in self.anomaly_types:
                f.write(f"{t}\n")

        # train_mixed.txt（正常三元组标签 0，异常三元组标签 1）
        mixed = [(tri, 0) for tri in self.triples] + \
                [(tri, 1) for tri in self.anomalies]
        random.shuffle(mixed)
        with open(os.path.join(output_dir, 'train_mixed.txt'), 'w', encoding='utf-8') as f:
            for (h, r, t), label in mixed:
                f.write(f"{self.id2ent[h]}\t{self.id2rel[r]}\t{self.id2ent[t]}\t{label}\n")

        # stats.json
        cnt = defaultdict(int)
        for t in self.anomaly_types:
            cnt[t] += 1
        stats = {
            'version': 'v6',
            'num_original_triples': self.num_original_triples,
            'num_anomalies': len(self.anomalies),
            'anomaly_ratio': self.anomaly_ratio,
            'type_distribution': dict(cnt),
            'description': (
                'V6 噪声: 随机替换(20%) + BERT相似替换(15%) + TransE对抗替换(15%) '
                '+ 逻辑违反[4a反对称反向+4b环路注入](25%) '
                '+ 语义社区违反[5a零概率转移+5b语义最远替换](25%)'
            ),
        }
        with open(os.path.join(output_dir, 'stats.json'), 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)

        print(f"  原始三元组: {self.num_original_triples}")
        print(f"  异常三元组: {len(self.anomalies)}")
        print(f"  混合训练集: {len(mixed)}")
        print("数据集生成完成!\n")


# ============================================================================
# 参数解析 & 入口
# ============================================================================
def get_args(anomaly_ratio):
    parser = argparse.ArgumentParser(description='Gen Anomaly V6')
    parser.add_argument('--dataset', type=str, default='wn18rr',
                        help='数据集名称: fb15k-237 或 wn18rr')
    parser.add_argument('--model_path', type=str, default=None,
                        help='预训练 BERT 路径（默认自动推断）')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--task', type=str, default='generate_anomaly')
    parser.add_argument('--max_seq_length', type=int, default=64)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--pin_memory', type=bool, default=False)
    parser.add_argument('--lm_lr', type=float, default=1e-4)
    parser.add_argument('--lm_label_smoothing', type=float, default=0.8)
    parser.add_argument('--n_communities', type=int, default=16,
                        help='K-Means 社区数量（应与 EnhancedCommunityScorer 一致）')
    parser.add_argument('--alpha_smooth', type=float, default=0.1,
                        help='Laplace 平滑系数（应与 EnhancedCommunityScorer 一致）')
    parser.add_argument('--min_rel_count', type=int, default=10,
                        help='低频关系回退阈值（应与 EnhancedCommunityScorer 一致）')

    args = parser.parse_args()
    args = vars(args)
    args['anomaly_ratio'] = anomaly_ratio

    # 推断路径（从 Code/data_process 往上两级到项目根目录）
    root_path = os.path.dirname(__file__)   # Code/data_process
    root_path = os.path.dirname(root_path)  # Code
    root_path = os.path.dirname(root_path)  # 项目根目录

    args['dataset_path'] = os.path.join(root_path, 'dataset', args['dataset'])
    if args['model_path'] is None:
        args['model_path'] = os.path.join(
            root_path, 'checkpoints', args['dataset'], 'bert-pretrained'
        )
    return args


if __name__ == '__main__':
    anomaly_ratios = [0.05]
    for ratio in anomaly_ratios:
        config = get_args(ratio)
        print(f"\n{'='*60}")
        print(f"数据集: {config['dataset']}")
        print(f"异常比例: {config['anomaly_ratio']}")
        print(f"数据路径: {config['dataset_path']}")
        print(f"{'='*60}\n")
        generator = Anomaly_Generator_V6(config)


# 向后兼容别名
Anomaly_Generator_V5 = Anomaly_Generator_V6
