import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.optim.adamw import AdamW
from transformers import get_cosine_schedule_with_warmup
from .utils import get_norms


class NBertBGE(nn.Module):
    """
    BGE-M3 based text encoder, replacing NBert (BERT MLM).

    Architecture:
    - Frozen BGE-M3 encodes context prompts -> [B, 1024]
    - recon_adapter: projects context to entity embedding space for reconstruction
    - entity_proj: projects pre-computed entity embeddings to same space
    - contrastive_adapter: projects context to [B, 3, 768] for Inter_Classifier compatibility

    Output interface is identical to NBert.link_prediction().
    """

    def __init__(self, args: dict, bge_tokenizer, bge_model, entity_embeddings: torch.Tensor):
        super(NBertBGE, self).__init__()

        # 1. hyper params
        self.device = torch.device(args['device'])
        self.lr = args['lm_lr']
        self.num_entities = entity_embeddings.shape[0]
        self.bge_dim = entity_embeddings.shape[1]  # 1024

        # 2. frozen BGE-M3
        self.bge_model = bge_model
        self.bge_tokenizer = bge_tokenizer
        # Ensure frozen
        self.bge_model.eval()
        for p in self.bge_model.parameters():
            p.requires_grad = False

        # 3. pre-computed entity embeddings (buffer, not trainable)
        self.register_buffer('entity_emb', entity_embeddings.float())  # [N_ent, 1024]

        # 4. trainable adapters
        recon_dim = 512
        # Reconstruction adapter: context -> entity space
        self.recon_adapter = nn.Sequential(
            nn.Linear(self.bge_dim, 1024),
            nn.GELU(),
            nn.LayerNorm(1024),
            nn.Dropout(0.1),
            nn.Linear(1024, recon_dim),
            nn.LayerNorm(recon_dim),
        )
        # Entity projection (pre-computed embeddings -> same space)
        self.entity_proj = nn.Sequential(
            nn.Linear(self.bge_dim, recon_dim),
        )
        # Learnable temperature
        self.temperature = nn.Parameter(torch.tensor(0.05))

        # Contrastive adapter: context -> [B, 3, 768] for Inter_Classifier
        self.contrastive_adapter = nn.Sequential(
            nn.Linear(self.bge_dim, 2048),
            nn.GELU(),
            nn.LayerNorm(2048),
            nn.Dropout(0.1),
            nn.Linear(2048, 3 * 768),
        )

        # 5. loss functions (same as NBert)
        if args.get('low_degree', True):
            label_smoothing = 0.8
        else:
            label_smoothing = 0
        self.loss_fc_each = nn.CrossEntropyLoss(
            label_smoothing=label_smoothing, reduction='none')
        self.score_loss_fc_each = nn.CrossEntropyLoss(reduction='none')

    def forward(self, batch_data):
        output = self.link_prediction(batch_data)
        return output['loss'], output['loss_info'], output['logits'], output['logits_score']

    def training_step(self, batch, batch_idx):
        loss, loss_info, logits, logits_score = self.forward(batch)
        return loss, loss_info, logits, logits_score

    def encode_text(self, input_ids, attention_mask):
        """
        Encode with frozen BGE-M3.
        Uses mean pooling + L2 normalize, consistent with precompute_bge_embeddings.py.
        Returns [B, 1024] fp32 tensor.
        """
        with torch.no_grad():
            outputs = self.bge_model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            token_emb = outputs.last_hidden_state.float()  # [B, seq_len, 1024]
            # Mean pooling with attention mask
            mask = attention_mask.unsqueeze(-1).float()    # [B, seq_len, 1]
            sum_emb = (token_emb * mask).sum(dim=1)        # [B, 1024]
            count = mask.sum(dim=1).clamp(min=1e-8)        # [B, 1]
            mean_emb = sum_emb / count                     # [B, 1024]
            # L2 normalize (matches pre-computed entity embeddings)
            emb = F.normalize(mean_emb, p=2, dim=1)       # [B, 1024]
        return emb

    def get_reconstruction_logits(self, ctx_emb):
        """
        ctx_emb: [B, 1024] -> logits: [B, num_entities]
        Same shape as original NBert's MLM logits sliced to entities.
        """
        ctx_proj = F.normalize(self.recon_adapter(ctx_emb), dim=-1)  # [B, recon_dim]
        ent_proj = F.normalize(self.entity_proj(self.entity_emb), dim=-1)  # [N_ent, recon_dim]
        # Cosine similarity scaled by temperature
        tau = self.temperature.abs().clamp(min=0.01)
        logits = torch.matmul(ctx_proj, ent_proj.T) / tau  # [B, num_entities]
        return logits

    def get_contrastive_repr(self, ctx_emb):
        """ctx_emb: [B, 1024] -> [B, 3, 768] for Inter_Classifier"""
        out = self.contrastive_adapter(ctx_emb)  # [B, 2304]
        return out.view(-1, 3, 768)

    def link_prediction(self, batch):
        """
        Core method. Output format identical to NBert.link_prediction():
        - loss: scalar training loss
        - loss_info: [(code, CE_score), ...] for ranking
        - logits: [head_repre(B,3,768), tail_repre(B,3,768)] for Inter_Classifier
        - logits_score: [(code, softmax_prob), ...] for score_function2/3
        """
        # 1. prepare data
        head_input_ids = batch['bge_head_prompts']['input_ids'].to(self.device)
        head_attn_mask = batch['bge_head_prompts']['attention_mask'].to(self.device)
        tail_input_ids = batch['bge_tail_prompts']['input_ids'].to(self.device)
        tail_attn_mask = batch['bge_tail_prompts']['attention_mask'].to(self.device)

        head_labels = batch['head_labels'].to(self.device)
        tail_labels = batch['tail_labels'].to(self.device)
        code = batch['code']
        confidence = batch['soft_labels'].to(self.device)

        # 2. encode with frozen BGE-M3
        head_ctx = self.encode_text(head_input_ids, head_attn_mask)  # [B, 1024]
        tail_ctx = self.encode_text(tail_input_ids, tail_attn_mask)  # [B, 1024]

        # 3. reconstruction logits [B, num_entities]
        head_logits = self.get_reconstruction_logits(head_ctx)
        tail_logits = self.get_reconstruction_logits(tail_ctx)

        # 4. losses (same as NBert)
        head_loss = self.loss_fc_each(head_logits, head_labels)
        tail_loss = self.loss_fc_each(tail_logits, tail_labels)
        head_score = self.score_loss_fc_each(head_logits, head_labels)
        tail_score = self.score_loss_fc_each(tail_logits, tail_labels)

        # 5. contrastive representations [B, 3, 768]
        head_repre = self.get_contrastive_repr(head_ctx)
        tail_repre = self.get_contrastive_repr(tail_ctx)

        # 6. scores for ranking (same format as NBert)
        B = len(code)
        head_logits_score = torch.softmax(head_logits, dim=-1)[list(range(B)), head_labels]
        tail_logits_score = torch.softmax(tail_logits, dim=-1)[list(range(B)), tail_labels]

        logits_score_val = head_logits_score + tail_logits_score
        logits = [head_repre, tail_repre]
        loss = confidence * (head_loss + tail_loss)
        score = head_score + tail_score
        train_loss = loss.mean()

        logits_score = [(c, l) for c, l in zip(code, logits_score_val.tolist())]
        loss_info = [(c, l) for c, l in zip(code, score.tolist())]

        return {
            'loss': train_loss,
            'rank': None,
            'logits': logits,
            'loss_info': loss_info,
            'logits_score': logits_score
        }

    def configure_optimizers(self, total_steps: int):
        parameters = self.get_parameters()
        opt = AdamW(parameters, eps=1e-6)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer=opt,
            num_warmup_steps=int(total_steps * 0.1),
            num_training_steps=total_steps
        )
        return {'optimizer': opt, 'scheduler': scheduler}

    def get_parameters(self):
        """Return only trainable adapter parameters (BGE-M3 is frozen)"""
        adapter_params = []
        for n, p in self.named_parameters():
            if p.requires_grad:
                adapter_params.append(p)
        return [
            {'params': adapter_params, 'weight_decay': 1e-2, 'lr': self.lr}
        ]

    def freeze(self):
        """BGE-M3 is already frozen. This freezes adapters too if needed."""
        for p in self.parameters():
            p.requires_grad = False

    def save_model(self, save_dir):
        """Save only adapter weights (not the frozen BGE-M3)"""
        os.makedirs(save_dir, exist_ok=True)
        adapter_state = {
            k: v for k, v in self.state_dict().items()
            if 'bge_model' not in k
        }
        torch.save(adapter_state, os.path.join(save_dir, 'nbertbge_adapters.pt'))

    def clip_grad_norm(self):
        trainable = [p for p in self.parameters() if p.requires_grad]
        if not trainable:
            return 'grads for NBertBGE: 0'
        norms = get_norms(trainable).item()
        clip_grad_norm_(trainable, max_norm=3.0)
        return f'grads for NBertBGE: {round(norms, 4)}'

    def grad_norm(self):
        trainable = [p for p in self.parameters() if p.requires_grad]
        if not trainable:
            return 0
        return round(get_norms(trainable).item(), 4)
