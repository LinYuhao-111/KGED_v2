"""
增强版关系逻辑异常检测器
- 修复环路检测 bug
- 关系类型自适应（反对称/对称/层级）
- 模式统计 + Laplace 平滑
- 长尾关系回退
"""
import torch
from collections import defaultdict


class EnhancedLogicScorer:
    def __init__(self, lines, temperature=2.0, device="cpu", 
                 alpha_smooth=0.1, min_rel_count=10):
        """
        Args:
            lines: dict, {'train': [...], 'dev': [...], ...}
            temperature: sigmoid 温度
            device: 计算设备
            alpha_smooth: Laplace 平滑系数
            min_rel_count: 低于此数量的关系回退到全局均值
        """
        self.device = device
        self.temperature = float(temperature)
        self.alpha_smooth = alpha_smooth
        self.min_rel_count = min_rel_count
        
        # 收集所有三元组
        all_lines = []
        for k in ["train", "dev", "test", "anomaly"]:
            if k in lines:
                all_lines.extend(lines[k])
        
        # 用于快速查找的集合（只存 (h,t) 对，忽略关系，用于环路检测）
        self.triple_set = set(all_lines)
        self.edge_set = set((h, t) for h, r, t in all_lines)
        
        # 出边索引：h -> {t1, t2, ...}
        self.out_edges = defaultdict(set)
        for h, r, t in all_lines:
            self.out_edges[h].add(t)
        
        # 统计关系属性并分类
        self._build_relation_profiles(all_lines)
        
        print(f"[EnhancedLogicScorer] Loaded {len(all_lines)} triples, "
              f"{len(self.rel_type)} relations")
        print(f"  Antisymmetric: {sum(1 for v in self.rel_type.values() if v == 'anti')}")
        print(f"  Symmetric: {sum(1 for v in self.rel_type.values() if v == 'sym')}")
        print(f"  Hierarchical: {sum(1 for v in self.rel_type.values() if v == 'hier')}")

    def _build_relation_profiles(self, all_lines):
        """
        统计每个关系的：
        - 正向/反向出现次数 -> 判断反对称/对称
        - 短环率 -> 判断层级/允许环
        """
        # 统计每个关系的正向和反向数量
        rel_count = defaultdict(int)
        rel_reverse_count = defaultdict(int)
        rel_cycle_count = defaultdict(int)
        
        triple_set_with_rel = set(all_lines)
        
        for h, r, t in all_lines:
            rel_count[r] += 1
            # 检查是否存在反向边 (t, r, h)
            if (t, r, h) in triple_set_with_rel:
                rel_reverse_count[r] += 1
            # 检查是否存在短环（t -> h 的边，任意关系）
            if (t, h) in self.edge_set:
                rel_cycle_count[r] += 1
        
        # 分类关系
        self.rel_type = {}  # 'anti', 'sym', 'hier'
        self.rel_stats = {}
        
        # 全局统计用于回退
        total_rev_ratio = sum(rel_reverse_count.values()) / max(sum(rel_count.values()), 1)
        total_cycle_ratio = sum(rel_cycle_count.values()) / max(sum(rel_count.values()), 1)
        
        self.global_rev_ratio = total_rev_ratio
        self.global_cycle_ratio = total_cycle_ratio
        
        for r in rel_count:
            count = rel_count[r]
            rev_ratio = rel_reverse_count[r] / max(count, 1)
            cycle_ratio = rel_cycle_count[r] / max(count, 1)
            
            # 分类
            if rev_ratio < 0.05:
                rtype = 'anti'  # 反对称
            elif rev_ratio > 0.7:
                rtype = 'sym'   # 对称
            else:
                rtype = 'hier'  # 层级/其它
            
            self.rel_type[r] = rtype
            self.rel_stats[r] = {
                'count': count,
                'rev_ratio': rev_ratio,
                'cycle_ratio': cycle_ratio,
            }
    
    def _get_relation_weights(self, r):
        """
        根据关系类型返回 (w_anti, w_cycle)
        """
        rtype = self.rel_type.get(r, 'hier')
        stats = self.rel_stats.get(r, None)
        
        # 长尾关系回退到全局
        if stats is None or stats['count'] < self.min_rel_count:
            # 使用温和的全局权重
            return 0.5, 0.5
        
        if rtype == 'anti':
            # 反对称关系：严格惩罚反向边，中等惩罚环路
            return 1.0, 0.6
        elif rtype == 'sym':
            # 对称关系：不惩罚反向边，轻惩罚环路
            return 0.0, 0.3
        else:  # hier
            # 层级关系：中等惩罚反向，强惩罚环路
            return 0.5, 0.8
    
    def _check_reverse(self, h, r, t):
        """检查是否存在反向边 (t, r, h)"""
        return (t, r, h) in self.triple_set
    
    def _check_cycle(self, h, t, max_depth=3):
        """
        检查是否存在从 t 到 h 的短返回路径（深度受限 BFS）
        修复了原来的 bug，增加了更细粒度的分数
        """
        # 自环检查
        if h == t:
            return 0.8  # 自环是中等严重的异常
        
        # 情况1：直接反向边 t -> h
        if (t, h) in self.edge_set:
            return 1.0
        
        # 情况2：2-跳或3-跳路径 t -> ... -> h
        if max_depth < 2:
            return 0.0
        
        # BFS 检查
        visited = {t}
        frontier = [t]
        
        for depth in range(max_depth):
            next_frontier = []
            for node in frontier:
                neighbors = self.out_edges.get(node, set())
                for neighbor in neighbors:
                    if neighbor == h:
                        # 找到返回路径，根据深度给不同分数
                        # depth=0 表示 1 跳，已在上面处理
                        # depth=1 表示 2 跳，返回 0.5
                        # depth=2 表示 3 跳，返回 0.33
                        return 1.0 / (depth + 2)
                    if neighbor not in visited:
                        visited.add(neighbor)
                        next_frontier.append(neighbor)
            frontier = next_frontier
            if not frontier:
                break
        
        return 0.0
    
    def score_batch(self, triples):
        """
        计算批次中每个三元组的逻辑异常分数
        
        Returns:
            torch.Tensor: shape (batch_size,), 分数越高表示越可能是异常
        """
        # 批量计算原始分数，避免循环中创建 tensor
        raw_scores = []
        
        for h, r, t in triples:
            # 获取关系权重
            w_anti, w_cycle = self._get_relation_weights(r)
            
            # 计算反向异常
            a_rev = 1.0 if self._check_reverse(h, r, t) else 0.0
            
            # 计算环路异常
            a_cycle = self._check_cycle(h, t, max_depth=3)
            
            # 加权组合
            raw = w_anti * a_rev + w_cycle * a_cycle
            raw_scores.append(raw)
        
        # 批量进行 Laplace 平滑 + sigmoid 映射
        raw_tensor = torch.tensor(raw_scores, dtype=torch.float32)
        smoothed = (raw_tensor + self.alpha_smooth) / (1.0 + 2 * self.alpha_smooth)
        scores = torch.sigmoid(self.temperature * smoothed)
        
        return scores.to(self.device)
    
    def get_anomaly_reason(self, h, r, t):
        """
        返回异常原因（用于可解释性）
        """
        reasons = []
        w_anti, w_cycle = self._get_relation_weights(r)
        
        if self._check_reverse(h, r, t) and w_anti > 0:
            reasons.append(f"reverse_edge_exists (w={w_anti:.2f})")
        
        cycle_score = self._check_cycle(h, t)
        if cycle_score > 0 and w_cycle > 0:
            reasons.append(f"return_path_exists (score={cycle_score:.2f}, w={w_cycle:.2f})")
        
        return reasons if reasons else ["no_logic_violation"]


# 向后兼容的别名
LogicScorer = EnhancedLogicScorer
