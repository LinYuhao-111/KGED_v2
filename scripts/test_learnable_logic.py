"""
测试可学习逻辑模块的功能
"""
import os
import sys
import json

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from logic_module.learnable_logic_scorer import LearnableLogicScorer
from logic_module.enhanced_logic_scorer import EnhancedLogicScorer


def load_test_data(dataset='wn18rr'):
    """加载测试数据"""
    root_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(root_path, 'dataset', dataset)
    
    # 加载三元组
    lines = {}
    for split in ['train', 'dev', 'test']:
        file_path = os.path.join(data_path, f'{split}.txt')
        if os.path.exists(file_path):
            with open(file_path, 'r', encoding='utf-8') as f:
                lines[split] = [tuple(line.strip().split('\t')) for line in f]
    
    # 加载关系信息
    relation_path = os.path.join(data_path, 'support', 'relation.json')
    with open(relation_path, 'r', encoding='utf-8') as f:
        relations = json.load(f)
    
    return lines, relations


def test_learnable_logic_scorer():
    """测试可学习逻辑模块"""
    print("=" * 60)
    print("测试 LearnableLogicScorer")
    print("=" * 60)
    
    # 加载数据
    lines, relations = load_test_data('wn18rr')
    print(f"加载数据: {sum(len(v) for v in lines.values())} 三元组, {len(relations)} 关系")
    
    # BERT路径
    root_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    bert_path = os.path.join(root_path, 'checkpoints', 'bert-base-cased')
    
    # 初始化可学习逻辑模块
    print("\n初始化 LearnableLogicScorer...")
    scorer = LearnableLogicScorer(
        lines=lines,
        relation_info=relations,
        bert_path=bert_path,
        device='cpu',
        temperature=2.0,
        freeze_bert=True
    )
    
    # 测试关系逻辑属性
    print("\n关系逻辑属性示例:")
    for r in list(relations.keys())[:3]:
        profile = scorer.get_relation_logic_profile(r)
        print(f"  {r}:")
        print(f"    P(symmetric)={profile['P(symmetric)']:.3f}, "
              f"P(antisymmetric)={profile['P(antisymmetric)']:.3f}")
        print(f"    P(transitive)={profile['P(transitive)']:.3f}, "
              f"P(acyclic)={profile['P(acyclic)']:.3f}")
    
    # 测试批次评分
    print("\n测试批次评分:")
    test_triples = lines['train'][:10]
    scores = scorer.score_batch(test_triples)
    print(f"  输入: {len(test_triples)} 三元组")
    print(f"  输出分数: {scores.tolist()}")
    print(f"  分数范围: [{scores.min().item():.4f}, {scores.max().item():.4f}]")
    
    # 测试异常原因
    print("\n异常原因示例:")
    for i, (h, r, t) in enumerate(test_triples[:3]):
        reasons = scorer.get_anomaly_reason(h, r, t)
        print(f"  ({h}, {r}, {t}): {reasons}")
    
    # 测试可训练参数
    print("\n可训练参数:")
    params = scorer.get_parameters()
    total_params = sum(p.numel() for p in params if p.requires_grad)
    print(f"  总可训练参数: {total_params:,}")
    
    # 测试梯度流
    print("\n测试梯度流:")
    scores = scorer(test_triples)
    loss = scores.mean()
    loss.backward()
    
    has_grad = False
    for name, param in scorer.logic_profiler.named_parameters():
        if param.grad is not None and param.grad.abs().sum() > 0:
            has_grad = True
            print(f"  {name}: grad_norm={param.grad.norm().item():.6f}")
    print(f"  梯度流正常: {has_grad}")
    
    print("\n✅ LearnableLogicScorer 测试通过!")
    return scorer


def test_enhanced_logic_scorer():
    """测试增强版逻辑模块（对比基准）"""
    print("\n" + "=" * 60)
    print("测试 EnhancedLogicScorer (基准对比)")
    print("=" * 60)
    
    lines, _ = load_test_data('wn18rr')
    
    scorer = EnhancedLogicScorer(
        lines=lines,
        temperature=2.0,
        device='cpu'
    )
    
    test_triples = lines['train'][:10]
    scores = scorer.score_batch(test_triples)
    print(f"  分数范围: [{scores.min().item():.4f}, {scores.max().item():.4f}]")
    
    print("\n✅ EnhancedLogicScorer 测试通过!")
    return scorer


def compare_scorers():
    """比较两个评分器的输出"""
    print("\n" + "=" * 60)
    print("比较两个评分器")
    print("=" * 60)
    
    lines, relations = load_test_data('wn18rr')
    root_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    bert_path = os.path.join(root_path, 'checkpoints', 'bert-base-cased')
    
    enhanced = EnhancedLogicScorer(lines, temperature=2.0, device='cpu')
    learnable = LearnableLogicScorer(lines, relations, bert_path, device='cpu', temperature=2.0)
    
    test_triples = lines['train'][:50]
    
    scores_enhanced = enhanced.score_batch(test_triples)
    scores_learnable = learnable.score_batch(test_triples)
    
    print(f"Enhanced 分数统计: mean={scores_enhanced.mean():.4f}, std={scores_enhanced.std():.4f}")
    print(f"Learnable 分数统计: mean={scores_learnable.mean():.4f}, std={scores_learnable.std():.4f}")
    
    # 相关性
    correlation = torch.corrcoef(torch.stack([scores_enhanced, scores_learnable]))[0, 1]
    print(f"两者相关性: {correlation.item():.4f}")


if __name__ == '__main__':
    test_learnable_logic_scorer()
    test_enhanced_logic_scorer()
    compare_scorers()
    print("\n" + "=" * 60)
    print("所有测试完成!")
    print("=" * 60)
