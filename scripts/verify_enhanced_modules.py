"""
验证脚本：测试增强版 LogicScorer 和 CommunityScorer 是否正常工作
"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import torch
from logic_module.enhanced_logic_scorer import EnhancedLogicScorer
from community_module.enhanced_community_scorer import EnhancedCommunityScorer


def load_triples(file_path):
    """加载三元组文件"""
    triples = []
    if os.path.exists(file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 3:
                    triples.append((parts[0], parts[1], parts[2]))
    return triples


def test_enhanced_modules(dataset='wn18rr'):
    """测试增强模块"""
    print(f"\n{'='*60}")
    print(f"测试数据集: {dataset}")
    print(f"{'='*60}\n")
    
    # 1. 加载数据
    base_path = os.path.join(os.path.dirname(__file__), 'dataset', dataset)
    
    train_triples = load_triples(os.path.join(base_path, 'train.txt'))
    dev_triples = load_triples(os.path.join(base_path, 'dev.txt'))
    test_triples = load_triples(os.path.join(base_path, 'test.txt'))
    
    anomaly_path = os.path.join(base_path, 'mixture_anomaly', '5', 'anomaly_triples.txt')
    anomaly_triples = load_triples(anomaly_path)
    
    print(f"数据加载:")
    print(f"  - 训练集: {len(train_triples)} 三元组")
    print(f"  - 验证集: {len(dev_triples)} 三元组")
    print(f"  - 测试集: {len(test_triples)} 三元组")
    print(f"  - 异常集: {len(anomaly_triples)} 三元组")
    
    lines = {
        'train': train_triples,
        'dev': dev_triples,
        'test': test_triples,
        'anomaly': anomaly_triples
    }
    
    # 2. 测试 EnhancedLogicScorer
    print(f"\n{'-'*40}")
    print("测试 EnhancedLogicScorer...")
    print(f"{'-'*40}")
    
    logic_scorer = EnhancedLogicScorer(lines, temperature=2.0, device='cpu')
    
    # 从正常数据和异常数据各取一些样本测试
    normal_sample = train_triples[:10]
    anomaly_sample = anomaly_triples[:10] if anomaly_triples else []
    
    print("\n正常三元组的逻辑分数:")
    normal_logic_scores = logic_scorer.score_batch(normal_sample)
    for i, (triple, score) in enumerate(zip(normal_sample, normal_logic_scores)):
        print(f"  [{i}] {triple[0][:20]:20} --{triple[1][:15]:15}--> {triple[2][:20]:20} | 分数: {score:.4f}")
    
    if anomaly_sample:
        print("\n异常三元组的逻辑分数:")
        anomaly_logic_scores = logic_scorer.score_batch(anomaly_sample)
        for i, (triple, score) in enumerate(zip(anomaly_sample, anomaly_logic_scores)):
            print(f"  [{i}] {triple[0][:20]:20} --{triple[1][:15]:15}--> {triple[2][:20]:20} | 分数: {score:.4f}")
    
    print(f"\n统计:")
    print(f"  正常集平均逻辑分数: {normal_logic_scores.mean():.4f}")
    if anomaly_sample:
        print(f"  异常集平均逻辑分数: {anomaly_logic_scores.mean():.4f}")
    
    # 3. 测试 EnhancedCommunityScorer
    print(f"\n{'-'*40}")
    print("测试 EnhancedCommunityScorer...")
    print(f"{'-'*40}")
    
    community_scorer = EnhancedCommunityScorer(lines, num_communities=16, device='cpu')
    
    print("\n正常三元组的社区分数:")
    normal_comm_scores = community_scorer.score_batch(normal_sample)
    for i, (triple, score) in enumerate(zip(normal_sample, normal_comm_scores)):
        info = community_scorer.get_community_info(*triple)
        print(f"  [{i}] Comm {info['head_community']:2} -> {info['tail_community']:2} | "
              f"P={info['transition_prob']:.4f} | 异常分: {score:.4f}"
              f"{' (fallback)' if info['is_fallback'] else ''}")
    
    if anomaly_sample:
        print("\n异常三元组的社区分数:")
        anomaly_comm_scores = community_scorer.score_batch(anomaly_sample)
        for i, (triple, score) in enumerate(zip(anomaly_sample, anomaly_comm_scores)):
            info = community_scorer.get_community_info(*triple)
            print(f"  [{i}] Comm {info['head_community']:2} -> {info['tail_community']:2} | "
                  f"P={info['transition_prob']:.4f} | 异常分: {score:.4f}"
                  f"{' (fallback)' if info['is_fallback'] else ''}")
    
    print(f"\n统计:")
    print(f"  正常集平均社区分数: {normal_comm_scores.mean():.4f}")
    if anomaly_sample:
        print(f"  异常集平均社区分数: {anomaly_comm_scores.mean():.4f}")
    
    # 4. 测试组合效果
    print(f"\n{'-'*40}")
    print("组合置信度惩罚效果:")
    print(f"{'-'*40}")
    
    base_conf = torch.ones(len(normal_sample))
    penalized_conf = base_conf * (1.0 - normal_logic_scores) * (1.0 - normal_comm_scores)
    
    print("\n正常三元组:")
    print(f"  原始置信度均值: {base_conf.mean():.4f}")
    print(f"  惩罚后置信度均值: {penalized_conf.mean():.4f}")
    
    if anomaly_sample:
        base_conf_a = torch.ones(len(anomaly_sample))
        penalized_conf_a = base_conf_a * (1.0 - anomaly_logic_scores) * (1.0 - anomaly_comm_scores)
        print("\n异常三元组:")
        print(f"  原始置信度均值: {base_conf_a.mean():.4f}")
        print(f"  惩罚后置信度均值: {penalized_conf_a.mean():.4f}")
    
    # 5. 验证期望行为
    print(f"\n{'='*60}")
    print("验证总结:")
    print(f"{'='*60}")
    
    success = True
    
    # 检查分数范围
    all_scores = torch.cat([normal_logic_scores, normal_comm_scores])
    if anomaly_sample:
        all_scores = torch.cat([all_scores, anomaly_logic_scores, anomaly_comm_scores])
    
    if all_scores.min() >= 0 and all_scores.max() <= 1:
        print("✓ 所有分数在 [0, 1] 范围内")
    else:
        print("✗ 分数超出 [0, 1] 范围!")
        success = False
    
    # 检查无NaN
    if not torch.isnan(all_scores).any():
        print("✓ 无 NaN 值")
    else:
        print("✗ 存在 NaN 值!")
        success = False
    
    # 检查模块初始化
    print("✓ LogicScorer 初始化成功")
    print("✓ CommunityScorer 初始化成功")
    
    if success:
        print("\n🎉 所有测试通过！增强模块可以正常工作。")
    else:
        print("\n⚠️ 存在问题，请检查上述错误。")
    
    return success


if __name__ == '__main__':
    # 测试两个数据集
    for dataset in ['wn18rr', 'fb15k-237']:
        try:
            test_enhanced_modules(dataset)
        except Exception as e:
            print(f"\n❌ 测试 {dataset} 时出错: {e}")
            import traceback
            traceback.print_exc()
