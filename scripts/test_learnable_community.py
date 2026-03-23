"""
测试可学习社区模块的功能
验证模块度矩阵构建、AE 训练、异常检测等
"""
import torch
import numpy as np
import sys
sys.path.append('.')

from community_module.learnable_community_module import (
    CommunityModularityMatrix,
    CommunityAutoEncoder,
    LearnableCommunityModule
)


def test_modularity_matrix():
    """测试模块度矩阵构建"""
    print("=" * 60)
    print("测试 1: 模块度矩阵构建")
    print("=" * 60)
    
    # 构造简单的测试数据
    triples = [
        ('e1', 'r1', 'e2'),
        ('e2', 'r1', 'e3'),
        ('e3', 'r1', 'e1'),  # 形成一个三角形社区
        ('e4', 'r2', 'e5'),  # 另一个社区
        ('e1', 'r3', 'e4'),  # 跨社区连边
    ]
    
    mod_matrix = CommunityModularityMatrix(triples, num_entities=5)
    
    print(f"实体数量: {mod_matrix.actual_num}")
    print(f"总边数: {mod_matrix.total_edges}")
    print(f"\n邻接矩阵 A:")
    print(mod_matrix.A)
    print(f"\n度向量:")
    print(mod_matrix.degree)
    print(f"\n模块度矩阵 B:")
    print(mod_matrix.B)
    
    # 验证 B 的性质
    print(f"\nB 的行和（应该接近 0）:")
    print(np.sum(mod_matrix.B, axis=1))
    
    print("✓ 模块度矩阵构建成功\n")


def test_community_ae():
    """测试社区 AutoEncoder"""
    print("=" * 60)
    print("测试 2: Community AutoEncoder")
    print("=" * 60)
    
    # 创建随机 B 矩阵用于测试
    num_nodes = 100
    B = torch.randn(num_nodes, num_nodes)
    B = (B + B.T) / 2  # 对称化
    
    # 构建 AE
    ae = CommunityAutoEncoder(
        num_nodes=num_nodes,
        hidden_dims=[64, 32],
        latent_dim=16
    )
    
    print(f"AE 参数量: {sum(p.numel() for p in ae.parameters()):,}")
    
    # 测试前向传播
    B_sample = B[:10]  # 取 10 个样本
    z_a, B_recon = ae(B_sample)
    
    print(f"输入 B shape: {B_sample.shape}")
    print(f"社区表示 z_a shape: {z_a.shape}")
    print(f"重构 B shape: {B_recon.shape}")
    
    # 计算重构损失
    loss = ae.reconstruction_loss(B_sample, B_recon)
    print(f"初始重构损失: {loss.item():.4f}")
    
    # 简单训练几步
    optimizer = torch.optim.Adam(ae.parameters(), lr=1e-3)
    
    print("\n训练 AE（100 步）...")
    for step in range(100):
        optimizer.zero_grad()
        z_a, B_recon = ae(B)
        loss = ae.reconstruction_loss(B, B_recon)
        loss.backward()
        optimizer.step()
        
        if (step + 1) % 20 == 0:
            print(f"  Step {step+1}: Loss = {loss.item():.4f}")
    
    print("✓ Community AE 训练成功\n")


def test_learnable_community_module():
    """测试完整的可学习社区模块"""
    print("=" * 60)
    print("测试 3: LearnableCommunityModule")
    print("=" * 60)
    
    # 构造测试数据
    triples_dict = {
        'train': [
            ('e1', 'r1', 'e2'),
            ('e2', 'r1', 'e3'),
            ('e3', 'r1', 'e1'),
            ('e4', 'r2', 'e5'),
            ('e5', 'r2', 'e6'),
            ('e1', 'r3', 'e4'),  # 跨社区
            ('e3', 'r3', 'e5'),  # 跨社区
        ],
        'dev': [
            ('e2', 'r1', 'e1'),
        ]
    }
    
    entity2idx = {f'e{i}': i for i in range(1, 7)}
    
    # 创建模块
    module = LearnableCommunityModule(
        triples=triples_dict,
        entity2idx=entity2idx,
        hidden_dims=[32, 16],
        latent_dim=8,
        device='cpu'
    )
    
    # 测试获取社区表示
    print("\n获取实体社区表示:")
    entities = ['e1', 'e2', 'e4']
    comm_emb = module.get_entity_community_embedding(entities)
    print(f"  {entities} 的社区表示 shape: {comm_emb.shape}")
    
    # 测试异常分数计算
    print("\n计算异常分数:")
    test_triples = [
        ('e1', 'r1', 'e2'),  # 社区内，应该分数低
        ('e1', 'r3', 'e5'),  # 跨社区，应该分数高
    ]
    scores = module.compute_anomaly_scores(test_triples)
    print(f"  社区内三元组 {test_triples[0]}: 分数 = {scores[0].item():.4f}")
    print(f"  跨社区三元组 {test_triples[1]}: 分数 = {scores[1].item():.4f}")
    
    # 测试重构损失
    print("\n重构损失:")
    loss = module.get_reconstruction_loss(test_triples)
    print(f"  Loss = {loss.item():.4f}")
    
    # 测试训练几步
    print("\n训练模块（50 步）...")
    optimizer = torch.optim.Adam(module.parameters(), lr=1e-3)
    
    for step in range(50):
        optimizer.zero_grad()
        loss = module.get_reconstruction_loss(triples_dict['train'])
        loss.backward()
        optimizer.step()
        
        if (step + 1) % 10 == 0:
            # 更新缓存
            module.update_embeddings()
            print(f"  Step {step+1}: Loss = {loss.item():.4f}")
    
    # 训练后重新计算异常分数
    print("\n训练后的异常分数:")
    scores_after = module.compute_anomaly_scores(test_triples)
    print(f"  社区内三元组: {scores[0].item():.4f} -> {scores_after[0].item():.4f}")
    print(f"  跨社区三元组: {scores[1].item():.4f} -> {scores_after[1].item():.4f}")
    
    print("✓ LearnableCommunityModule 测试成功\n")


def test_gateway():
    """测试 Gateway 融合"""
    print("=" * 60)
    print("测试 4: CommunityGateway")
    print("=" * 60)
    
    from community_module.learnable_community_module import CommunityGateway
    
    # 创建 Gateway
    gateway = CommunityGateway(main_dim=128, community_dim=32)
    
    # 测试数据
    batch_size = 16
    main_features = torch.randn(batch_size, 128)
    community_features = torch.randn(batch_size, 32)
    
    # 融合
    fused = gateway(main_features, community_features)
    
    print(f"主特征 shape: {main_features.shape}")
    print(f"社区特征 shape: {community_features.shape}")
    print(f"融合后 shape: {fused.shape}")
    
    # 验证门控值
    gate_input = torch.cat([main_features, community_features], dim=-1)
    gate_weight = gateway.gate(gate_input)
    print(f"\n门控权重范围: [{gate_weight.min().item():.3f}, {gate_weight.max().item():.3f}]")
    print(f"门控权重均值: {gate_weight.mean().item():.3f}")
    
    print("✓ Gateway 测试成功\n")


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("可学习社区模块测试")
    print("=" * 60 + "\n")
    
    try:
        test_modularity_matrix()
        test_community_ae()
        test_learnable_community_module()
        test_gateway()
        
        print("=" * 60)
        print("所有测试通过！✓")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
