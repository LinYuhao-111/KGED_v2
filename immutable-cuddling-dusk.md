# Plan: Upgrade CCA Text Encoder from BERT to Frozen BGE-M3

## Context

当前 KGED_v2 项目使用 BERT-base (110M 参数，全部可训练) 做文本编码，通过 [MASK] token 的 MLM 预测来重建实体。这种方式在语义相似噪声上表现有限。

**目标**：用冻结的 BGE-M3 (566M 参数，fp16) 替换 BERT，配合轻量可训练 MLP 适配器，利用更强的预训练语义表示提升错误检测能力。4090 (24GB) 显存完全满足需求（预估占用 ~10GB）。

**核心设计**：保持 NFormer、Inter_Classifier、LogicScorer、CommunityScorer 的接口完全不变，仅替换文本编码器部分。

---

## Architecture

```
当前:
  BERT [MASK] MLM → logits[B, num_entities] → CE loss
  BERT hidden[3 positions] → [B, 3, 768] → Inter_Classifier

升级后:
  BGE-M3 (frozen) → ctx_emb[B, 1024]
    → recon_adapter → cosine_sim(ctx, E_T) / τ → logits[B, num_entities] → CE loss (同格式!)
    → contrastive_adapter → [B, 2304] → reshape [B, 3, 768] → Inter_Classifier (同格式!)
```

关键兼容性：
- 重建 logits `[B, num_entities]` 形状与原 BERT MLM 切片后完全一致 → score_function2/3 无需修改
- 对比表示 `[B, 3, 768]` 形状与原 BERT 输出一致 → Inter_Classifier 零修改
- head_labels/tail_labels (0-indexed token_id) 直接兼容新 logits

---

## Step 0: 预计算实体嵌入 (一次性)

**新建文件**: `precompute_bge_embeddings.py`

- 加载 entity.json，按 token_id 顺序（`for idx, e in enumerate(entities)`）排列
- 用 BGE-M3 编码每个实体: `"{raw_name}: {desc}"`, max_length=256
- 保存 `checkpoints/{dataset}/bge_entity_embeddings.pt`:
  - `{'embeddings': tensor[num_entities, 1024], 'entity_ids': list}`
- FB15K-237: 14,541 实体 → ~60MB, ~6秒
- WN18RR: 40,943 实体 → ~168MB, ~16秒

---

## Step 1: 新建 NBertBGE 文本编码器

**新建文件**: `Code/models/nbertbge.py`

### 类结构

```python
class NBertBGE(nn.Module):
    def __init__(self, args, bge_tokenizer, bge_model, entity_embeddings):
        # === 冻结的 BGE-M3 ===
        self.bge_model = bge_model       # AutoModel, fp16, requires_grad=False
        self.bge_tokenizer = bge_tokenizer  # 仅用于 encode_text 内部 (collate_fn 已预 tokenize)

        # === 预计算实体嵌入 (buffer, 不参与训练) ===
        self.register_buffer('entity_emb', entity_embeddings)  # [N_ent, 1024]

        # === 可训练适配器 ===
        # 重建适配器: context → 实体空间投影
        self.recon_adapter = nn.Sequential(
            nn.Linear(1024, 1024), nn.GELU(), nn.LayerNorm(1024),
            nn.Linear(1024, 512))
        # 实体投影 (将预计算嵌入投影到同一空间)
        self.entity_proj = nn.Linear(1024, 512)
        # 可学习温度
        self.temperature = nn.Parameter(torch.tensor(0.05))
        # 对比适配器: context → [B, 3, 768] (兼容 Inter_Classifier)
        self.contrastive_adapter = nn.Sequential(
            nn.Linear(1024, 2048), nn.GELU(), nn.LayerNorm(2048),
            nn.Linear(2048, 3 * 768))

        # === 损失函数 (与原 NBert 完全一致) ===
        self.loss_fc_each = nn.CrossEntropyLoss(label_smoothing=..., reduction='none')
        self.score_loss_fc_each = nn.CrossEntropyLoss(reduction='none')
```

### 核心方法

```python
def encode_text(self, input_ids, attention_mask):
    """冻结 BGE-M3 前向，返回 CLS 嵌入"""
    with torch.no_grad():
        out = self.bge_model(input_ids=input_ids, attention_mask=attention_mask)
    return out.last_hidden_state[:, 0, :].float()  # [B, 1024]

def get_reconstruction_logits(self, ctx_emb):
    """ctx_emb [B, 1024] → logits [B, num_entities]"""
    ctx_proj = F.normalize(self.recon_adapter(ctx_emb), dim=-1)
    ent_proj = F.normalize(self.entity_proj(self.entity_emb), dim=-1)
    return (ctx_proj @ ent_proj.T) / self.temperature.abs().clamp(min=0.01)

def get_contrastive_repr(self, ctx_emb):
    """ctx_emb [B, 1024] → [B, 3, 768]"""
    return self.contrastive_adapter(ctx_emb).view(-1, 3, 768)
```

### link_prediction 输出格式 (与原 NBert 完全一致)

```python
return {
    'loss': train_loss,                              # scalar
    'loss_info': [(code, score), ...],               # per-triplet CE loss
    'logits': [head_repre(B,3,768), tail_repre],     # 给 Inter_Classifier
    'logits_score': [(code, softmax_prob), ...]      # 给 score_function2/3
}
```

### 其他接口方法 (保持与 NBert 一致)
- `forward()`, `training_step()` → 路由到 link_prediction
- `get_parameters()` → 只返回适配器参数 (BGE-M3 冻结)
- `save_model()` → 只保存适配器权重
- `clip_grad_norm()`, `grad_norm()`, `freeze()`

### 可训练参数量
- recon_adapter: 1024×1024 + 1024×512 ≈ 1.6M
- entity_proj: 1024×512 ≈ 0.5M
- contrastive_adapter: 1024×2048 + 2048×2304 ≈ 6.8M
- **总计: ~9M** (vs 原 BERT 110M)

---

## Step 2: 修改数据管道

**修改文件**: `Code/data_process/dataset.py`

### 2.1 KGCDataModule 构造函数
- 新增参数 `bge_tokenizer=None`
- 新增属性 `self.use_bge = bge_tokenizer is not None`

### 2.2 create_one_example() 新增 BGE prompt
```python
# 使用 raw_name (自然语言) 而非 [E_i] (BERT 特殊 token)
if self.use_bge:
    bge_head_prompt = f'Predict the subject entity: ? {r_name} {t_raw_name}. {t_desc}'
    bge_tail_prompt = f'Predict the object entity: {h_raw_name} {r_name} ?. {h_desc}'
    triple_example['bge_head_prompt'] = bge_head_prompt
    triple_example['bge_tail_prompt'] = bge_tail_prompt
```

### 2.3 新增 bge_batch_encoding()
```python
def bge_batch_encoding(self, inputs):
    encoded = self.bge_tokenizer(
        inputs, padding='max_length', truncation=True,
        max_length=self.max_seq_length, return_tensors='pt')
    return {'input_ids': encoded['input_ids'],
            'attention_mask': encoded['attention_mask']}
```

### 2.4 collate_fn() 修改
```python
if self.use_bge:
    bge_head = self.bge_batch_encoding([d['bge_head_prompt'] for d in batch_data])
    bge_tail = self.bge_batch_encoding([d['bge_tail_prompt'] for d in batch_data])
    # 跳过 BERT text_batch_encoding (节省时间)
    text_data, text_head_prompts, text_tail_prompts = None, None, None
else:
    # 原有 BERT tokenization 逻辑不变
    ...

return_dict['bge_head_prompts'] = bge_head if self.use_bge else None
return_dict['bge_tail_prompts'] = bge_tail if self.use_bge else None
```

### 保留的部分 (不修改)
- `resize_tokenizer()` — 仍需运行，NFormer 依赖其设置的 args
- `get_vocab()` — 结构编码器的词表，不变
- 结构相关的 batch 字段 — 全部不变
- `head_labels`, `tail_labels` — 0-indexed token_id，直接兼容新模型

---

## Step 3: 修改训练脚本

**修改文件**: `train_CCA_v2.py`

### 3.1 新增命令行参数
```python
parser.add_argument('--use_bge', action='store_true', default=False,
                    help='使用 BGE-M3 替代 BERT 作为文本编码器')
parser.add_argument('--bge_model_path', type=str, default='BAAI/bge-m3',
                    help='BGE-M3 模型路径 (HuggingFace 或本地路径)')
parser.add_argument('--bge_max_seq_length', type=int, default=128,
                    help='BGE-M3 最大序列长度')
```

### 3.2 _load_dataset() 修改
```python
if config.get('use_bge', False):
    from transformers import AutoTokenizer
    bge_tokenizer = AutoTokenizer.from_pretrained(config['bge_model_path'])
else:
    bge_tokenizer = None

data_module = KGCDataModule(config, tokenizer,
                            bge_tokenizer=bge_tokenizer,
                            encode_text=True, encode_struc=True)
```

### 3.3 _load_model() 修改
```python
if config.get('use_bge', False):
    from transformers import AutoModel, AutoTokenizer
    from Code.models.nbertbge import NBertBGE

    bge_model = AutoModel.from_pretrained(config['bge_model_path'],
                                          torch_dtype=torch.float16)
    bge_model.eval()
    for p in bge_model.parameters():
        p.requires_grad = False

    bge_tokenizer = AutoTokenizer.from_pretrained(config['bge_model_path'])

    emb_path = os.path.join(root_path, 'checkpoints', config['dataset'],
                            'bge_entity_embeddings.pt')
    entity_embs = torch.load(emb_path)['embeddings']

    text_model = NBertBGE(config, bge_tokenizer, bge_model,
                          entity_embs).to(config['device'])
else:
    # 原有 BERT 加载逻辑不变
    bert_encoder = BertForMaskedLM.from_pretrained(text_encoder_path)
    text_model = NBert(config, tokenizer, bert_encoder).to(config['device'])

# NFormer, Inter_Classifier 完全不变
```

### 不需要修改的部分
- `_train_one_epoch()` — 调用 `text_model.training_step()` 接口一致
- `score_function2()`, `score_function3()` — 使用 `(code, score)` 列表，格式一致
- `update_soft_label()` — 与文本编码器无关
- `validate()` — 与文本编码器无关
- `_init_error_detectors()` — LogicScorer/CommunityScorer 独立
- `_compute_error_scores()`, `_apply_confidence_penalty()` — 独立
- `configure_optimizers()` → 调用 `text_model.get_parameters()` 接口一致
- Inter_Classifier — 输入 [B,3,768] 格式不变，零修改

---

## Step 4: 更新模块导出

**修改文件**: `Code/models/__init__.py` 和 `Code/__init__.py`

```python
from .models.nbertbge import NBertBGE  # 新增
```

---

## 显存预算 (RTX 4090, 24GB)

| 组件 | 占用 |
|------|------|
| BGE-M3 frozen (fp16) | ~1.1 GB |
| 实体嵌入 E_T (FB15K) | ~60 MB |
| 适配器参数+梯度+优化器 | ~100 MB |
| NFormer (不变) | ~650 MB |
| Inter_Classifier (不变) | ~10 MB |
| batch=256 激活值 | ~6-8 GB |
| **总计** | **~10 GB** |
| **剩余** | **~14 GB** |

---

## 验证方案

1. **预计算验证**: 运行 `precompute_bge_embeddings.py --dataset fb15k-237`，确认输出 shape `[14541, 1024]`
2. **单 batch 测试**: 在 train_CCA_v2.py 中 `--use_bge --epoch 1`，验证:
   - loss 能正常计算和下降
   - `text_logits_score` 格式正确 `[(code, float), ...]`
   - `text_logits` 形状 `[B, 3, 768]` 传入 Inter_Classifier 无报错
   - `nvidia-smi` 确认显存 <15GB
3. **完整训练**: 运行 10 个 epoch，对比原 BERT 的 precision@top-K
4. **向后兼容**: 不加 `--use_bge` 时原 BERT 流程不受影响

---

## 关键文件清单

| 操作 | 文件 |
|------|------|
| 新建 | `precompute_bge_embeddings.py` |
| 新建 | `Code/models/nbertbge.py` |
| 修改 | `Code/data_process/dataset.py` (add bge_tokenizer, bge prompts, bge_batch_encoding) |
| 修改 | `train_CCA_v2.py` (add --use_bge flag, conditional model loading) |
| 修改 | `Code/__init__.py`, `Code/models/__init__.py` (export NBertBGE) |
| 不变 | `Code/models/nformer.py`, `Code/models/inter_classifier.py`, `Code/models/knowformer.py` |
| 不变 | `logic_module/`, `community_module/`, `utils.py` |
| 弃用 | `pretrain_bert.py` (BGE-M3 无需预训练，用预计算替代) |
