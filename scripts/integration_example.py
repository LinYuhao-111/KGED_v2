"""
集成可学习社区模块到 CCA 训练流程的示例代码
展示阶段 1 的集成方式（多任务学习，不修改主模型）
"""

# ============================================================
# 1. 在 __init__ 中初始化可学习社区模块
# ============================================================

def __init__(self, config):
    # ... 原有代码 ...
    
    # 构建 entity2idx 映射（如果还没有）
    if not hasattr(self.data_module, 'entity2idx'):
        entities = list(self.data_module.entities)
        self.data_module.entity2idx = {e: i for i, e in enumerate(entities)}
    
    # 初始化可学习社区模块
    from community_module.learnable_community_module import LearnableCommunityModule
    
    print("[CCATrainer] Initializing learnable community module...")
    self.learnable_community = LearnableCommunityModule(
        triples=self.data_module.lines,
        entity2idx=self.data_module.entity2idx,
        hidden_dims=config.get('community_hidden_dims', [256, 128, 64]),
        latent_dim=config.get('community_latent_dim', 32),
        device='cpu'  # 社区模块在 CPU 上运行更快（稀疏矩阵）
    ).to('cpu')
    
    # 将社区模块的参数加入优化器
    # 方案 A：使用单独的优化器
    self.community_opt = torch.optim.Adam(
        self.learnable_community.parameters(),
        lr=config.get('community_lr', 1e-3)
    )
    
    # 方案 B：加入联合优化器（需要修改 configure_optimizers）
    # self.joint_params.extend(list(self.learnable_community.parameters()))


# ============================================================
# 2. 修改训练循环，添加社区重构损失
# ============================================================

def _train_one_epoch(self, epoch):
    text_loss_info = 0
    struc_loss_info = 0 if not self.return_all_layer else [0] * len(self.struc_model.embeddings)
    inter_loss_info = 0
    batch_text_logits_score = []
    batch_struc_logits_score = []
    
    # 用于记录社区损失
    community_loss_info = 0
    
    # ... 原有代码 ...
    
    for batch_idx, batch_data in enumerate(bar):
        triples = batch_data['data']  # 提取三元组
        
        # -------------------- 原有的模型训练 --------------------
        # (保持不变)
        use_errors = epoch > self.config.get('err_warmup_epochs', 4)
        if use_errors:
            logic_scores, comm_scores = self._compute_error_scores(batch_data)
        
        # Text model
        if epoch > threshold:
            batch_data['soft_labels'] = torch.tensor([bert_soft_label[code] for code in batch_data['code']])
        if use_errors:
            batch_data['soft_labels'] = self._apply_confidence_penalty(batch_data['soft_labels'], logic_scores, comm_scores)
        
        text_batch_loss, text_info, text_logits, text_logits_score = self.text_model.training_step(batch_data, batch_idx)
        text_loss_info += text_info
        batch_text_logits_score += text_logits_score
        
        # Struc model
        if epoch > threshold:
            batch_data['soft_labels'] = torch.tensor([transformer_soft_label[code] for code in batch_data['code']])
        if use_errors:
            batch_data['soft_labels'] = self._apply_confidence_penalty(batch_data['soft_labels'], logic_scores, comm_scores)
        
        struc_batch_loss, struc_info, struc_logits, struc_logits_score = self.struc_model.training_step(batch_data, self.return_all_layer)
        if self.return_all_layer:
            for i in range(len(struc_info)):
                struc_loss_info[i] += struc_info[i]
        else:
            struc_loss_info += struc_info
            batch_struc_logits_score += struc_logits_score
        
        # Inter model
        if epoch > threshold:
            batch_data['soft_labels'] = torch.tensor([self.inter_soft_label[code] for code in batch_data['code']])
        if use_errors:
            batch_data['soft_labels'] = self._apply_confidence_penalty(batch_data['soft_labels'], logic_scores, comm_scores)
        
        inter_batch_loss, inter_info, inter_logits = self.inter_classifier(text_logits, struc_logits, batch_data, text_logits_score, struc_logits_score)
        inter_loss_info += inter_info
        
        # -------------------- 新增：社区重构损失 --------------------
        # 只在第 err_warmup_epochs 轮后启用
        if use_errors:
            # 计算社区重构损失
            community_batch_loss = self.learnable_community.get_reconstruction_loss(triples)
            community_loss_info += community_batch_loss.item()
        else:
            community_batch_loss = torch.tensor(0.0).to(self.config['device'])
        
        # -------------------- 总损失 --------------------
        joint_batch_loss = text_batch_loss + struc_batch_loss + inter_batch_loss
        
        if use_errors:
            # 添加社区重构损失（可微分，会产生梯度）
            lambda_comm = self.config.get('lambda_community', 0.1)
            joint_batch_loss = joint_batch_loss + lambda_comm * community_batch_loss
            
            # 可选：保留原有的静态规则正则化
            # joint_batch_loss = joint_batch_loss + \
            #     self.config.get('lambda_logic', 0.1) * logic_scores.mean() + \
            #     self.config.get('lambda_comm', 0.1) * comm_scores.mean()
        
        # -------------------- 反向传播 --------------------
        accum = int(self.config.get('grad_accum_steps', 1))
        
        if self.scaler is not None:
            self.scaler.scale(joint_batch_loss / accum).backward()
        else:
            (joint_batch_loss / accum).backward()
        
        if (batch_idx + 1) % accum == 0:
            if self.scaler is not None:
                self.scaler.unscale_(self.joint_opt)
                self.scaler.step(self.joint_opt)
                self.scaler.update()
            else:
                self.joint_opt.step()
            
            # 同时更新社区模块（如果使用单独的优化器）
            if hasattr(self, 'community_opt'):
                self.community_opt.step()
                self.community_opt.zero_grad()
            
            torch.cuda.empty_cache()
            self.joint_opt.zero_grad()
        
        # -------------------- 周期性更新社区表示缓存 --------------------
        if use_errors and batch_idx % self.config.get('community_update_freq', 100) == 0:
            self.learnable_community.update_embeddings()
        
        if self.joint_sche is not None:
            self.joint_sche.step()
        
        joint_loss_info += inter_info
        
        # 更新进度条显示
        if use_errors:
            bar.set_description(f'Epoch {epoch} | Loss: {joint_batch_loss.item():.4f} | Comm: {community_batch_loss.item():.4f}')
    
    # 打印社区损失统计
    if use_errors:
        print(f"  Community reconstruction loss: {community_loss_info / len(self.train_dl):.4f}")
    
    return text_loss_info, struc_loss_info, inter_loss_info, batch_text_logits_score, batch_struc_logits_score


# ============================================================
# 3. 修改 _compute_error_scores（可选，使用可学习的异常分数）
# ============================================================

def _compute_error_scores(self, batch_data):
    triples = batch_data['data']
    
    # 方案 A：只用静态规则
    # logic_scores = self.logic_scorer.score_batch(triples)
    # comm_scores = self.community_scorer.score_batch(triples)
    
    # 方案 B：混合静态规则和可学习分数
    logic_scores = self.logic_scorer.score_batch(triples)
    static_comm_scores = self.community_scorer.score_batch(triples)
    learnable_comm_scores = self.learnable_community.compute_anomaly_scores(triples)
    
    # 加权组合（早期更依赖静态，后期更依赖学习）
    # comm_scores = 0.5 * static_comm_scores + 0.5 * learnable_comm_scores
    
    # 方案 C：只用可学习分数
    comm_scores = learnable_comm_scores
    
    return logic_scores.detach(), comm_scores.detach()


# ============================================================
# 4. 修改参数配置（在 get_args 中添加）
# ============================================================

def get_args():
    parser = argparse.ArgumentParser()
    
    # ... 原有参数 ...
    
    # 社区模块相关参数
    parser.add_argument('--use_learnable_community', action='store_true', default=True,
                       help='使用可学习的社区模块')
    parser.add_argument('--community_latent_dim', type=int, default=32,
                       help='社区潜表示维度')
    parser.add_argument('--community_hidden_dims', type=str, default='256,128,64',
                       help='社区 AE 隐藏层维度（逗号分隔）')
    parser.add_argument('--lambda_community', type=float, default=0.1,
                       help='社区重构损失权重')
    parser.add_argument('--community_lr', type=float, default=1e-3,
                       help='社区模块学习率')
    parser.add_argument('--community_update_freq', type=int, default=100,
                       help='社区表示缓存更新频率（batch）')
    
    args = parser.parse_args()
    config = vars(args)
    
    # 解析隐藏层维度
    if isinstance(config['community_hidden_dims'], str):
        config['community_hidden_dims'] = [int(x) for x in config['community_hidden_dims'].split(',')]
    
    return config


# ============================================================
# 5. 保存和加载社区模块（可选）
# ============================================================

def save_checkpoint(self, epoch, path):
    """保存检查点"""
    checkpoint = {
        'epoch': epoch,
        'text_model': self.text_model.state_dict(),
        'struc_model': self.struc_model.state_dict(),
        'inter_classifier': self.inter_classifier.state_dict(),
        # 新增：保存社区模块
        'learnable_community': self.learnable_community.state_dict() if hasattr(self, 'learnable_community') else None,
        'optimizer': self.joint_opt.state_dict(),
        'community_optimizer': self.community_opt.state_dict() if hasattr(self, 'community_opt') else None,
    }
    torch.save(checkpoint, path)
    print(f"Checkpoint saved to {path}")


def load_checkpoint(self, path):
    """加载检查点"""
    checkpoint = torch.load(path)
    
    self.text_model.load_state_dict(checkpoint['text_model'])
    self.struc_model.load_state_dict(checkpoint['struc_model'])
    self.inter_classifier.load_state_dict(checkpoint['inter_classifier'])
    
    # 加载社区模块
    if 'learnable_community' in checkpoint and checkpoint['learnable_community'] is not None:
        if hasattr(self, 'learnable_community'):
            self.learnable_community.load_state_dict(checkpoint['learnable_community'])
            self.learnable_community.update_embeddings()  # 更新缓存
            print("Learnable community module loaded")
    
    self.joint_opt.load_state_dict(checkpoint['optimizer'])
    
    if 'community_optimizer' in checkpoint and checkpoint['community_optimizer'] is not None:
        if hasattr(self, 'community_opt'):
            self.community_opt.load_state_dict(checkpoint['community_optimizer'])
    
    print(f"Checkpoint loaded from {path}, epoch {checkpoint['epoch']}")
    return checkpoint['epoch']


# ============================================================
# 使用示例
# ============================================================

if __name__ == '__main__':
    """
    运行命令：
    
    python train_CCA.py \
        --use_learnable_community \
        --community_latent_dim 32 \
        --lambda_community 0.1 \
        --community_lr 1e-3 \
        --err_warmup_epochs 4
    
    预期效果：
    - 前 4 轮：只训练主模型
    - 第 5 轮开始：加入社区重构损失
    - 社区重构损失应该逐渐下降
    - 异常检测性能应该有所提升
    """
    pass
