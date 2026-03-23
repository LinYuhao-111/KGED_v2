import numpy as np
import random
import torch
import math
import matplotlib.pyplot as plt
from random import shuffle
import os   
import json
import numpy as np
import torch
from tqdm import tqdm
from similarity_trainer import Similarity_Trainer
from transformers import BertForMaskedLM, BertTokenizer
import argparse
from collections import defaultdict

# ============================================================================
# 新增模块1: 关系角色分析器（用于生成关系角色约束违反异常）
# ============================================================================
class RelationRoleAnalyzer:
    """
    为每个关系学习 head/tail 的角色特征分布
    用于生成"关系角色约束违反"类型的异常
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
        
        # 预计算每个实体的度数
        self.entity_degrees = self._compute_entity_degrees()
        
        # 关系 → (head_candidates, tail_candidates, head_degree_stats, tail_degree_stats)
        self.rel_role_profiles = self._compute_role_profiles()
        
        print(f"[RelationRoleAnalyzer] 初始化完成，分析了 {len(self.rel_role_profiles)} 个关系的角色分布")
    
    def _compute_entity_degrees(self):
        """计算每个实体的出入度"""
        degrees = defaultdict(lambda: {'in': 0, 'out': 0, 'total': 0})
        for h, r, t in self.triples:
            degrees[h]['out'] += 1
            degrees[h]['total'] += 1
            degrees[t]['in'] += 1
            degrees[t]['total'] += 1
        return dict(degrees)
    
    def _compute_role_profiles(self):
        """统计每个关系的 head/tail 特征分布"""
        rel_roles = defaultdict(lambda: {
            'heads': set(),
            'tails': set(),
            'head_degrees': [],
            'tail_degrees': []
        })
        
        for h, r, t in self.triples:
            rel_roles[r]['heads'].add(h)
            rel_roles[r]['tails'].add(t)
            rel_roles[r]['head_degrees'].append(self.entity_degrees.get(h, {}).get('total', 0))
            rel_roles[r]['tail_degrees'].append(self.entity_degrees.get(t, {}).get('total', 0))
        
        # 计算分布统计
        role_profiles = {}
        for r, stats in rel_roles.items():
            head_degrees = np.array(stats['head_degrees']) if stats['head_degrees'] else np.array([0])
            tail_degrees = np.array(stats['tail_degrees']) if stats['tail_degrees'] else np.array([0])
            
            role_profiles[r] = {
                'head_candidates': stats['heads'],
                'tail_candidates': stats['tails'],
                'head_mean_degree': np.mean(head_degrees),
                'head_std_degree': np.std(head_degrees) + 1e-8,
                'tail_mean_degree': np.mean(tail_degrees),
                'tail_std_degree': np.std(tail_degrees) + 1e-8,
            }
        
        return role_profiles
    
    def is_role_violation(self, h, r, t):
        """判断 (h, r, t) 是否违反角色约束"""
        if r not in self.rel_role_profiles:
            return False
        
        profile = self.rel_role_profiles[r]
        
        # head 不在该关系的典型 head 集合中
        if h not in profile['head_candidates']:
            return True
        
        # tail 不在该关系的典型 tail 集合中
        if t not in profile['tail_candidates']:
            return True
        
        return False
    
    def get_role_mismatch_score(self, entity, r, role_type='head'):
        """计算实体是否符合某个角色的"离群程度"（0-1）"""
        if r not in self.rel_role_profiles:
            return 0.0
        
        profile = self.rel_role_profiles[r]
        entity_degree = self.entity_degrees.get(entity, {}).get('total', 0)
        
        if role_type == 'head':
            z_score = abs(entity_degree - profile['head_mean_degree']) / profile['head_std_degree']
        else:
            z_score = abs(entity_degree - profile['tail_mean_degree']) / profile['tail_std_degree']
        
        return min(z_score / 3, 1.0)  # 归一化到 0-1
    
    def generate_role_violation_anomalies(self, num_anomalies, triples_list):
        """生成关系角色约束违反的异常"""
        anomalies = []
        selected_triples = []
        attempts = 0
        max_attempts = num_anomalies * 15
        
        while len(anomalies) < num_anomalies and attempts < max_attempts:
            attempts += 1
            
            # 随机选一条边
            h_ori, r, t_ori = random.choice(triples_list)
            
            # 策略1：交换 head 和 tail（50%概率）
            if random.random() < 0.5:
                h_new, t_new = t_ori, h_ori
                
                # 检查是否真的违反了角色约束且不存在
                if self.is_role_violation(h_new, r, t_new) and (h_new, r, t_new) not in self.triple_set:
                    anomalies.append((h_new, r, t_new))
                    selected_triples.append((h_ori, r, t_ori))
            
            # 策略2：用"角色不匹配"的实体替换
            else:
                replace_head = random.random() < 0.5
                
                if replace_head:
                    # 找离群的 head 候选
                    candidates = [
                        e for e in range(self.num_entity)
                        if (e, r, t_ori) not in self.triple_set 
                        and e != h_ori
                        and self.get_role_mismatch_score(e, r, 'head') > 0.5
                    ]
                    if candidates:
                        h_new = random.choice(candidates[:100])  # 限制候选数量
                        anomalies.append((h_new, r, t_ori))
                        selected_triples.append((h_ori, r, t_ori))
                else:
                    # 找离群的 tail 候选
                    candidates = [
                        e for e in range(self.num_entity)
                        if (h_ori, r, e) not in self.triple_set 
                        and e != t_ori
                        and self.get_role_mismatch_score(e, r, 'tail') > 0.5
                    ]
                    if candidates:
                        t_new = random.choice(candidates[:100])
                        anomalies.append((h_ori, r, t_new))
                        selected_triples.append((h_ori, r, t_ori))
        
        print(f"[RelationRoleAnalyzer] 生成了 {len(anomalies)} 个角色约束违反异常")
        return selected_triples[:num_anomalies], anomalies[:num_anomalies]


# ============================================================================
# 新增模块2: 关系条件化社区分析器（用于生成跨社区异常）
# ============================================================================
class RelationConditionedCommunityAnalyzer:
    """
    在每个关系的子图上发现社区，并学习社区转移概率
    用于生成"关系条件化的跨社区异常"
    """
    
    def __init__(self, triples, ent2id, rel2id, id2ent, id2rel, n_communities=10):
        self.triples = triples
        self.triple_set = set(triples)
        self.ent2id = ent2id
        self.rel2id = rel2id
        self.id2ent = id2ent
        self.id2rel = id2rel
        self.num_entity = len(ent2id)
        self.num_relation = len(rel2id)
        self.n_communities = n_communities
        
        # 构建邻接表加速查询
        self.head_to_triples = defaultdict(list)
        self.tail_to_triples = defaultdict(list)
        self.rel_to_triples = defaultdict(list)
        for h, r, t in triples:
            self.head_to_triples[h].append((h, r, t))
            self.tail_to_triples[t].append((h, r, t))
            self.rel_to_triples[r].append((h, r, t))
        
        # 关系 → 社区分配（使用基于图结构的启发式方法）
        self.rel_communities = self._compute_relation_conditioned_communities()
        
        # 关系 → (h_comm, t_comm) 转移概率
        self.rel_transition_probs = self._compute_transition_probs()
        
        print(f"[CommunityAnalyzer] 初始化完成，分析了 {len(self.rel_communities)} 个关系的社区结构")
    
    def _compute_relation_conditioned_communities(self):
        """为每个关系的子图做社区检测（使用标签传播的简化版本）"""
        rel_communities = {}
        
        for r in range(self.num_relation):
            # 提取该关系的子图
            subgraph_triples = self.rel_to_triples.get(r, [])
            
            if len(subgraph_triples) < 10:
                # 边太少，使用基于度数的分桶
                rel_communities[r] = self._degree_based_community(r)
                continue
            
            # 构建该关系子图的邻接信息
            entity_neighbors = defaultdict(set)
            entities_in_subgraph = set()
            
            for h, _, t in subgraph_triples:
                entity_neighbors[h].add(t)
                entity_neighbors[t].add(h)
                entities_in_subgraph.add(h)
                entities_in_subgraph.add(t)
            
            # 使用简化的标签传播算法
            communities = self._label_propagation(entity_neighbors, entities_in_subgraph)
            
            # 对不在子图中的实体，使用默认社区
            full_communities = {}
            for e in range(self.num_entity):
                if e in communities:
                    full_communities[e] = communities[e]
                else:
                    full_communities[e] = hash(e) % self.n_communities
            
            rel_communities[r] = full_communities
        
        return rel_communities
    
    def _degree_based_community(self, r):
        """基于度数的社区分配（作为fallback）"""
        communities = {}
        subgraph_triples = self.rel_to_triples.get(r, [])
        
        # 统计子图中实体的度数
        entity_degree = defaultdict(int)
        for h, _, t in subgraph_triples:
            entity_degree[h] += 1
            entity_degree[t] += 1
        
        # 按度数分桶
        for e in range(self.num_entity):
            degree = entity_degree.get(e, 0)
            # 按对数分桶
            if degree == 0:
                communities[e] = 0
            else:
                communities[e] = min(int(np.log2(degree + 1)), self.n_communities - 1)
        
        return communities
    
    def _label_propagation(self, entity_neighbors, entities_in_subgraph, max_iter=10):
        """简化的标签传播社区检测"""
        # 初始化：每个实体是自己的社区
        labels = {e: i % self.n_communities for i, e in enumerate(entities_in_subgraph)}
        
        entities_list = list(entities_in_subgraph)
        
        for _ in range(max_iter):
            random.shuffle(entities_list)
            changed = False
            
            for e in entities_list:
                neighbors = entity_neighbors.get(e, set())
                if not neighbors:
                    continue
                
                # 统计邻居的标签
                label_counts = defaultdict(int)
                for n in neighbors:
                    if n in labels:
                        label_counts[labels[n]] += 1
                
                if label_counts:
                    # 选择出现最多的标签
                    new_label = max(label_counts, key=label_counts.get)
                    if labels[e] != new_label:
                        labels[e] = new_label
                        changed = True
            
            if not changed:
                break
        
        # 将标签映射到 0 ~ n_communities-1
        unique_labels = list(set(labels.values()))
        label_map = {l: i % self.n_communities for i, l in enumerate(unique_labels)}
        
        return {e: label_map[l] for e, l in labels.items()}
    
    def _compute_transition_probs(self):
        """计算每个关系的 (h_comm, t_comm) 转移概率"""
        rel_transition_counts = defaultdict(lambda: defaultdict(int))
        
        for h, r, t in self.triples:
            h_comm = self.rel_communities[r].get(h, 0)
            t_comm = self.rel_communities[r].get(t, 0)
            rel_transition_counts[r][(h_comm, t_comm)] += 1
        
        # 转换为概率
        rel_transition_probs = {}
        for r, counts in rel_transition_counts.items():
            total = sum(counts.values())
            rel_transition_probs[r] = {
                trans: count / total for trans, count in counts.items()
            }
        
        return rel_transition_probs
    
    def is_unusual_community_transition(self, h, r, t, threshold=0.05):
        """判断 (h, r, t) 的社区转移是否罕见"""
        if r not in self.rel_communities or r not in self.rel_transition_probs:
            return False
        
        h_comm = self.rel_communities[r].get(h, 0)
        t_comm = self.rel_communities[r].get(t, 0)
        
        prob = self.rel_transition_probs[r].get((h_comm, t_comm), 0)
        return prob < threshold
    
    def generate_community_anomalies(self, num_anomalies, triples_list):
        """生成跨社区异常"""
        anomalies = []
        selected_triples = []
        attempts = 0
        max_attempts = num_anomalies * 20
        
        while len(anomalies) < num_anomalies and attempts < max_attempts:
            attempts += 1
            
            # 随机选一条边
            h, r, t = random.choice(triples_list)
            
            if r not in self.rel_transition_probs:
                continue
            
            # 获取当前的社区转移
            h_comm = self.rel_communities[r].get(h, 0)
            t_comm = self.rel_communities[r].get(t, 0)
            
            # 找稀有的社区转移
            all_transitions = self.rel_transition_probs[r].items()
            rare_transitions = [
                (h_c, t_c) for (h_c, t_c), prob in all_transitions
                if h_c == h_comm and prob < 0.1 and t_c != t_comm
            ]
            
            if not rare_transitions:
                # 如果没有稀有转移，尝试随机选一个不同的社区
                other_communities = [c for c in range(self.n_communities) if c != t_comm]
                if other_communities:
                    rare_transitions = [(h_comm, random.choice(other_communities))]
            
            if rare_transitions:
                _, target_t_comm = random.choice(rare_transitions)
                
                # 找在 target_t_comm 社区的实体
                candidates = [
                    e for e in range(self.num_entity)
                    if self.rel_communities[r].get(e, 0) == target_t_comm
                    and (h, r, e) not in self.triple_set
                    and e != t
                ]
                
                if candidates:
                    t_new = random.choice(candidates[:100])  # 限制候选数量
                    anomalies.append((h, r, t_new))
                    selected_triples.append((h, r, t))
        
        print(f"[CommunityAnalyzer] 生成了 {len(anomalies)} 个跨社区异常")
        return selected_triples[:num_anomalies], anomalies[:num_anomalies]

class Anomaly_Generator():
    def __init__(self,config):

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
        # entity to neighbor
        self.e2neighbor = {}
        # relation_map is to store the triplets of one relation for finding similar entity
        self.r2h_set = {}
        self.r2t_set = {}

        self.e2neighbor_secondary = {}
        # calculate the data
        self.r2num = dict()
        self.e2num = dict()

        self.entities, self.relations = self.read_support()
        print(f'Number of entities: {len(self.entities)}; Number of relations: {len(self.relations)}')

        # 2.1 expand the tokenizer for BERT
       

        self.lines = self.read_lines()
        self.num_entity = len(self.id2ent)
        self.num_relation = len(self.rel2id)
        self.triples = self.lines['train']
        self.num_original_triples = len(self.triples)

        self.triple_ori_set = set(self.triples)
        self.num_anomalies = int((self.anomaly_ratio * self.num_original_triples) / (1 - self.anomaly_ratio))
        # self.num_anomalies = int(self.anomaly_ratio * self.num_original_triples)

        # ============================================================================
        # 新增：初始化关系角色分析器和社区分析器
        # ============================================================================
        print("\n" + "="*60)
        print("初始化新噪声生成模块...")
        print("="*60)
        
        self.role_analyzer = RelationRoleAnalyzer(
            self.triples, self.ent2id, self.rel2id, self.id2ent, self.id2rel
        )
        
        self.community_analyzer = RelationConditionedCommunityAnalyzer(
            self.triples, self.ent2id, self.rel2id, self.id2ent, self.id2rel,
            n_communities=10
        )
        
        print("="*60 + "\n")

        self.selected_triples, self.anomalies, self.anomaly_types = self.inject_anomaly()            
        self.calculate_distribution()
        self.output()
        
                
    
            
    def get_next_hop_neighbor(self, origin_hop_neighbor):
        next_hop_neighbor = {}
        for (h, r, t) in tqdm(self.triples):
            if h in next_hop_neighbor.keys():                
                next_hop_neighbor[h] = next_hop_neighbor[h].union(origin_hop_neighbor[t])
            else:
                next_hop_neighbor[h] = origin_hop_neighbor[t]
                
            if t in next_hop_neighbor.keys():                
                next_hop_neighbor[t] = next_hop_neighbor[t].union(origin_hop_neighbor[h])
            else:
                next_hop_neighbor[t] = origin_hop_neighbor[h]
                
        return next_hop_neighbor    

        
   
    
    def calculate_distribution(self):
        n2rel = dict()
        n2ent = dict()
        for key, value in self.r2num.items():
            if value not in n2rel.keys():
                n2rel[value] = 0
            n2rel[value]+=1
        for key, value in self.e2num.items():
            if value not in n2ent.keys():
                n2ent[value] = 0
            n2ent[value]+=1


        
            
    def get_add_ent_id(self, ent, add=True):
        if ent in self.ent2id:
            ent_id = self.ent2id[ent]
        elif add:
            ent_id = len(self.ent2id)
            self.ent2id[ent] = ent_id
            self.id2ent[ent_id] = ent
        else:
            #print(ent)
            ent_id=-1

        return ent_id

    def get_add_rel_id(self, rel):
        if rel in self.rel2id:
            rel_id = self.rel2id[rel]
        else:
            rel_id = len(self.rel2id)
            self.rel2id[rel] = rel_id
            self.id2rel[rel_id] = rel
        return rel_id

    def output(self):
        ratios = [0.05]     #添加异常的比例 5%
        for ratio in ratios:
            num_anomalies = int((ratio * self.num_original_triples) / (1 - ratio))
            type = "mixture_anomaly_v3"  # 避免覆盖旧版数据
            folder_path = os.path.join(self.data_path,type,str(int(ratio*100)))
            if not os.path.exists(folder_path):
                os.makedirs(folder_path)
            data_paths = {
                'selected_triples': os.path.join(self.data_path,type,str(int(ratio*100)), 'selected_triples.txt'),
                'anomaly_triples': os.path.join(self.data_path,type,str(int(ratio*100)), 'anomaly_triples.txt'),
                'anomaly_types': os.path.join(self.data_path,type,str(int(ratio*100)), 'anomaly_types.txt'),
            }
            
            # 输出 selected_triples
            with open(data_paths['selected_triples'], "w") as f:
                for triple in self.selected_triples[: num_anomalies]:
                    h, r, t = triple
                    head = self.id2ent[h]
                    tail = self.id2ent[t]
                    rel = self.id2rel[r]
                    f.write(head + '\t' + rel + '\t' + tail + '\n')
            
            # 输出 anomaly_triples
            with open(data_paths['anomaly_triples'], "w") as f:
                for triple in self.anomalies[: num_anomalies]:
                    h, r, t = triple
                    head = self.id2ent[h]
                    tail = self.id2ent[t]
                    rel = self.id2rel[r]
                    f.write(head + '\t' + rel + '\t' + tail + '\n')
            
            # 输出 anomaly_types [新增]
            with open(data_paths['anomaly_types'], "w") as f:
                for atype in self.anomaly_types[: num_anomalies]:
                    f.write(atype + '\n')
            
            # 输出统计信息
            stats_path = os.path.join(folder_path, 'anomaly_statistics.json')
            type_counts = defaultdict(int)
            for t in self.anomaly_types[:num_anomalies]:
                type_counts[t] += 1
            
            stats = {
                'total_original_triples': self.num_original_triples,
                'total_anomalies': num_anomalies,
                'anomaly_ratio': ratio,
                'type_distribution': dict(type_counts),
                'type_percentages': {k: v/num_anomalies*100 for k, v in type_counts.items()}
            }
            
            with open(stats_path, 'w') as f:
                json.dump(stats, f, indent=2)
            
            print(f"\n输出文件到: {folder_path}")
            print(f"  - selected_triples.txt")
            print(f"  - anomaly_triples.txt")
            print(f"  - anomaly_types.txt [新增]")
            print(f"  - anomaly_statistics.json [新增]")

    def read_support(self):
        """
        read entities and relations from files
        :return: two Python Dict objects
        """
        entity_path = os.path.join(self.data_path, 'support', 'entity.json')
        entities = json.load(open(entity_path, 'r', encoding='utf-8'))
        for idx, e in enumerate(entities):  # 14541
            new_name = f'[E_{idx}]'
            raw_name = entities[e]['name']
            desc = entities[e]['desc']
            entities[e] = {
                'token_id': idx,  # used for filtering
                'name': new_name,  # new token to be added in tokenizer because raw name may consist many tokens
                'desc': desc,  # entity description, which improve the performance significantly
                'raw_name': raw_name,  # meaningless for the model, but can be used to print texts for debugging
            }

        relation_path = os.path.join(self.data_path, 'support', 'relation.json')
        relations = json.load(open(relation_path, 'r', encoding='utf-8'))
        for idx, r in enumerate(relations):  # 237
            sep1, sep2, sep3, sep4, sep5 = f'[R_{idx}_SEP1]', f'[R_{idx}_SEP2]', f'[R_{idx}_SEP3]', f'[R_{idx}_SEP4]',  f'[R_{idx}_SEP5]'
            name = relations[r]['name']
            relations[r] = {
                'sep1': sep1,  # sep1 to sep4 are used as soft prompts
                'sep2': sep2,
                'sep3': sep3,
                'sep4': sep4,
                'sep5': sep5,
                'name': name,  # raw name of relations, we do not need new tokens to replace raw names
            }

        return entities, relations

    def read_lines(self):
        """
        read triplets from  files
        :return: a Python Dict, {train: [], dev: [], test: []}
        """
        data_paths = {
            'train': os.path.join(self.data_path, 'train.txt'),
            'dev': os.path.join(self.data_path, 'dev.txt'),
            'test': os.path.join(self.data_path, 'test.txt')
        }

        lines = dict()
        for mode in data_paths:
            data_path = data_paths[mode]
            raw_data = list()

            # 1. read triplets from files
            with open(data_path, 'r', encoding='utf-8') as f:
                for line in f:
                    h, r, t = str(line).strip().split('\t')
                    raw_data.append((h, r, t))

            # 2. filter triplets which have no textual information
            data = list()
            for h, r, t in raw_data:
                if (h in self.entities) and (t in self.entities) and (r in self.relations):
                    head_id = self.get_add_ent_id(h)
                    rel_id = self.get_add_rel_id(r)
                    tail_id = self.get_add_ent_id(t)
                    data.append((head_id, rel_id, tail_id))
                    if rel_id not in self.r2h_set.keys():
                        self.r2h_set[rel_id] = set()
                        self.r2t_set[rel_id] = set()
                    self.r2h_set[rel_id].add(h)
                    self.r2t_set[rel_id].add(t)

                    if rel_id not in self.r2num.keys():
                        self.r2num[rel_id] = 0
                    if head_id not in self.e2num.keys():
                        self.e2num[head_id] = 0
                    if tail_id not in self.r2num.keys():
                        self.e2num[tail_id] = 0
                    self.r2num[rel_id] += 1
                    self.e2num[head_id] += 1
                    self.e2num[tail_id] += 1 
                    if head_id in self.e2neighbor.keys():
                        self.e2neighbor[head_id].add(tail_id)
                    else:
                        self.e2neighbor[head_id]= set()
                        self.e2neighbor[head_id].add(tail_id)
                        
                    if tail_id in self.e2neighbor.keys():
                        self.e2neighbor[tail_id].add(head_id)
                    else:
                        self.e2neighbor[tail_id]= set()
                        self.e2neighbor[tail_id].add(head_id)
                    
                    
            if len(raw_data) > len(data):
                raise ValueError('There are some triplets missing textual information')
            lines[mode] = data
        for rel in self.r2h_set.keys():
            self.r2h_set[rel] = list(self.r2h_set[rel])
            self.r2t_set[rel] = list(self.r2t_set[rel])
        lines['train'] = lines['train'] + lines['dev'] + lines['test']

        return lines

    def get_vocab(self):
        """
        construct the vocab for our KGE module
        :return: two Python Dict
        """
        tokens = ['[CLS]','[PAD]', '[MASK]', '[SEP]', self.no_relation_token]
        entity_names = [e for e in self.entities]
        relation_names = []
        for r in self.relations:
            relation_names += [r, f'{r}_reverse']

        entity_begin_idx = len(tokens)
        entity_end_idx = len(tokens) + len(entity_names)
        relation_begin_idx = len(tokens) + len(entity_names)
        relation_end_idx = len(tokens) + len(entity_names) + len(relation_names)

        tokens = tokens + entity_names + relation_names
        vocab = dict()
        for idx, token in enumerate(tokens):
            vocab[token] = idx

        return vocab, {
            'struc_entity_begin_idx': entity_begin_idx,
            'struc_entity_end_idx': entity_end_idx,
            'struc_relation_begin_idx': relation_begin_idx,
            'struc_relation_end_idx': relation_end_idx,
        }

    def delete_invalid_pos_triples(self, pos_triples):

        new_pos_triples = []
        for head, rel, tail in pos_triples:
            if len(self.r2h_set[rel]) <= 5 or len(self.r2t_set[rel]) <= 5:
                continue
            new_pos_triples.append((head, rel, tail))
        return new_pos_triples




    def inject_anomaly(self):
        """
        注入异常：5种类型，各占20%
        1. 随机替换 (random)
        2. 相似替换 (similar_bert)  
        3. 对抗替换 (adversarial)
        4. 关系角色约束违反 (role_violation) [新增]
        5. 跨社区异常 (community_anomaly) [新增]
        """
        print("\n" + "="*60)
        print("开始注入异常 (5种类型，各占20%)")
        print("="*60)
        
        original_triples = self.triples
        
        # 每种类型的数量 (各20%)
        sample_num_per_type = self.num_anomalies // 5
        overflow_factor = 1.15  # 多生成15%以防去重后不够
        
        all_selected = []
        all_anomalies = []
        all_types = []
        
        # ============================================================================
        # 类型1: 随机替换 (20%)
        # ============================================================================
        print(f"\n[1/5] 生成随机替换异常 (目标: {sample_num_per_type})")
        idx = random.sample(range(0, self.num_original_triples - 1), int(sample_num_per_type * overflow_factor))
        selected_triples1 = [original_triples[idx[i]] for i in range(len(idx))]
        anomalies1 = self.randomly_replaced(selected_triples1)
        print(f"      生成了 {len(anomalies1)} 个随机替换异常")
        
        # ============================================================================
        # 类型2: 相似替换 BERT (20%)
        # ============================================================================
        print(f"\n[2/5] 生成相似替换异常 (BERT) (目标: {sample_num_per_type})")
        idx = random.sample(range(0, self.num_original_triples - 1), int(sample_num_per_type * overflow_factor))
        selected_triples2 = [original_triples[idx[i]] for i in range(len(idx))]
        selected_triples2, anomalies2 = self.similarly_bert_replaced(selected_triples2)
        selected_triples2 = selected_triples2[:int(sample_num_per_type * overflow_factor)]
        anomalies2 = anomalies2[:int(sample_num_per_type * overflow_factor)]
        print(f"生成了 {len(anomalies2)} 个相似替换异常")
        
        # ============================================================================
        # 类型3: 对抗替换 TransE (20%)
        # ============================================================================
        print(f"\n[3/5] 生成对抗替换异常 (TransE) (目标: {sample_num_per_type})")
        selected_triples3, anomalies3 = self.adversarial_replaced(int(sample_num_per_type * overflow_factor))
        selected_triples3 = selected_triples3[:int(sample_num_per_type * overflow_factor)]
        anomalies3 = anomalies3[:int(sample_num_per_type * overflow_factor)]
        print(f"生成了 {len(anomalies3)} 个对抗替换异常")
        
        # ============================================================================
        # 类型4: 关系角色约束违反 (20%) [新增]
        # ============================================================================
        print(f"\n[4/5] 生成关系角色约束违反异常 (目标: {sample_num_per_type})")
        selected_triples4, anomalies4 = self.role_analyzer.generate_role_violation_anomalies(
            int(sample_num_per_type * overflow_factor), original_triples
        )
        
        # ============================================================================
        # 类型5: 跨社区异常 (20%) [新增]
        # ============================================================================
        print(f"\n[5/5] 生成跨社区异常 (目标: {sample_num_per_type})")
        selected_triples5, anomalies5 = self.community_analyzer.generate_community_anomalies(
            int(sample_num_per_type * overflow_factor), original_triples
        )
        
        # ============================================================================
        # 合并所有异常并去重
        # ============================================================================
        print("\n合并所有异常并去重...")
        
        # 按类型组织
        type_data = [
            (selected_triples1, anomalies1, 'random'),
            (selected_triples2, anomalies2, 'similar_bert'),
            (selected_triples3, anomalies3, 'adversarial'),
            (selected_triples4, anomalies4, 'role_violation'),
            (selected_triples5, anomalies5, 'community_anomaly'),
        ]
        
        final_anomaly_set = set()
        final_anomaly_list = []
        final_selected_list = []
        final_type_list = []
        
        # 每种类型按目标数量采样
        for selected, anomalies, atype in type_data:
            count = 0
            indices = list(range(len(anomalies)))
            random.shuffle(indices)
            
            for i in indices:
                if count >= sample_num_per_type:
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
        print("\n" + "="*60)
        print("异常生成完成! 统计:")
        print("="*60)
        type_counts = defaultdict(int)
        for t in anomaly_types:
            type_counts[t] += 1
        
        for atype, count in sorted(type_counts.items()):
            pct = count / len(anomaly_types) * 100 if anomaly_types else 0
            print(f"  {atype:20s}: {count:5d} ({pct:5.1f}%)")
        print(f"  {'总计':20s}: {len(anomalies):5d}")
        print("="*60 + "\n")
        
        return selected_triples, anomalies, anomaly_types

    def adversarial_replaced(self,num_anomalies):
        trainer = Similarity_Trainer(3, self.triples, self.config, self.id2ent, self.id2rel, self.ent2id, self.rel2id, self.entities, self.relations)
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
            while anomaly in self.triple_ori_set or anomaly == None:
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
        trainer =  Similarity_Trainer(2, self.triples, self.config, self.id2ent, self.id2rel, self.ent2id, self.rel2id, self.entities, self.relations, self.r2h_set, self.r2t_set)
        r2h_similar_index, r2t_similar_index = trainer.get_similar_result()
        selected_triples, neg_triples = self.similarly_replaced(selected_triples, r2h_similar_index, r2t_similar_index)
        return selected_triples, neg_triples
        




    def similarly_replaced(self, correct_triples, r2h_similar_index=None, r2t_similar_index=None):
        neg_triples = []
        new_selected_triples = []
        anomaly = None
        for head, rel, tail in tqdm(correct_triples):
            anomaly = None
            head_list = self.r2h_set[rel]
            tail_list = self.r2t_set[rel]
            head_pos = head_list.index(self.id2ent[head])
            tail_pos = tail_list.index(self.id2ent[tail])
            count = 0
            while anomaly in self.triple_ori_set or anomaly == None:
                count += 1
                new_head, new_relation, new_tail = head, rel, tail
                if len(head_list) == 1:
                    replaced_pos = 1
                elif len(tail_list) == 1:
                    replaced_pos = 0
                else:
                    replaced_pos = random.randint(0, 1)

                if replaced_pos == 0:
                    if r2h_similar_index == None:
                        similar_index = random.randint(0, len(head_list) - 1)
                    else:
                        # similar_index = r2h_similar_index[rel][head_pos]
                        prob = r2h_similar_index[rel][head_pos]
                        similar_index = random.choices(list(range(len(head_list))), weights = prob, k=1)[0]
                        # similar_index = random.choices(list(range(len(head_list))),  k=1)[0]
                    new_head = int(self.get_add_ent_id(head_list[similar_index], False))
                else:
                    if r2t_similar_index == None:
                        similar_index = random.randint(0, len(tail_list) - 1)
                    else:
                        # similar_index = r2t_similar_index[rel][tail_pos]
                        prob = r2t_similar_index[rel][tail_pos]
                        similar_index = random.choices(list(range(len(tail_list))), weights = prob, k=1)[0]
                        # similar_index = random.choices(list(range(len(tail_list))),  k=1)[0]
                    new_tail = int(self.get_add_ent_id(tail_list[similar_index], False))
                
                anomaly = (new_head, new_relation, new_tail)
                
                # skip the neighbor:
                # if new_head in self.e2neighbor[new_tail] or new_tail in self.e2neighbor[new_head]:
                #     anomaly = None
                    
                if count >= 30:
                    count = -1
                    break
                # print(anomaly)
            if count != -1:
                neg_triples.append(anomaly)
                new_selected_triples.append((head, rel, tail))
        return new_selected_triples, neg_triples



def get_args( anomaly_ratio):
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='fb15k-237', help='select a dataset: fb15k-237 or wn18rr')
    
    parser.add_argument('--model_path', type=str, default='checkpoints/fb15k-237/bert-pretrained')
    parser.add_argument('--device', type=str, default='cuda:1', help='select a gpu like cuda:0')
    parser.add_argument('--task', type=str, default='generate_anomaly')
    parser.add_argument('--max_seq_length', type=int, default=64, help='max sequence length for inputs to bert')
    parser.add_argument('--lm_lr', type=float, default=5e-5, help='learning rate for language model')
    parser.add_argument('--lm_label_smoothing', type=float, default=0.8, help='label smoothing for language model')
    # about the training network structure
    parser.add_argument('--batch_size', type=int, default=256, help='batch size')
    # 2. some unimportant parameters, only need to change when your server/pc changes, I do not change these
    parser.add_argument('--num_workers', type=int, default=32, help='num workers for Dataloader')
    parser.add_argument('--pin_memory', type=bool, default=True, help='pin memory')


    args = parser.parse_args()
    args = vars(args)
    # args['anomaly_type'] = anomaly_type
    args['anomaly_ratio'] = anomaly_ratio
    root_path = os.path.dirname(__file__)
    root_path = os.path.dirname(root_path)
    root_path = os.path.dirname(root_path)
    path = os.path.join(root_path, 'dataset', args['dataset'])  
    args['dataset_path'] = path
    return args


if __name__ == '__main__':

    anomaly_ratios = [0.05]

    for anomaly_ratio in anomaly_ratios:
        config = get_args(anomaly_ratio)
        anomaly_gen = Anomaly_Generator(config)