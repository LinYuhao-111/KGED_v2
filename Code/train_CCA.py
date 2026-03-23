import os
from time import time, strftime, localtime
from tqdm import tqdm
import json
import torch
import shutil
import random
import argparse
import numpy as np
import itertools
from transformers import BertTokenizer, BertForMaskedLM, BertConfig, get_cosine_schedule_with_warmup
from contiguous_params import ContiguousParams
from sklearn.decomposition import PCA

from Code import KGCDataModule
from Code import NBert, NFormer, Knowformer, Inter_Classifier
from utils import save_model, load_model, score2str
from torch.optim.adamw import AdamW
import matplotlib.pyplot as plt
# 可切换的错误检测器导入
# 原版
# from logic_module.logic_scorer import LogicScorer
# from community_module.community_scorer import CommunityScorer
# 增强版（基于统计规则）
from logic_module.enhanced_logic_scorer import EnhancedLogicScorer
# 可学习版本（BERT语义 + 统计 → MLP预测软逻辑属性）
from logic_module.learnable_logic_scorer import LearnableLogicScorer
# 可学习社区模块
from community_module.learnable_community_module import LearnableCommunityModule

os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"

def set_result_path(args, name):
    root_path = os.path.dirname(__file__)
    result_dir = os.path.join(root_path, 'result', args['dataset'], name, args['complex'], str(int(args['anomaly_ratio']*100)))
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)
    return result_dir

def get_args():
    parser = argparse.ArgumentParser()
    # 1. about training
    parser.add_argument('--task', type=str, default='train', help='train')
    parser.add_argument('--model_path', type=str, default='')
    

    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--beta', type=float, default=0.5)
    parser.add_argument('--epoch', type=int, default=20, help='epoch')
    parser.add_argument('--batch_size', type=int, default=256, help='batch size')
    parser.add_argument('--device', type=str, default='cuda:2', help='select a gpu like cuda:0')
    parser.add_argument('--dataset', type=str, default='fb15k-237', help='select a dataset: fb15k-237 or wn18rr')
    parser.add_argument('--complex', type=str, default='mixture_anomaly',
                        help='anomaly dataset folder under dataset/<dataset>/, e.g. mixture_anomaly_v2 or mixture_anomaly_v4')
    parser.add_argument('--max_seq_length', type=int, default=64, help='max sequence length for inputs to bert')
    # about neighbors
    parser.add_argument('--extra_encoder', action='store_true', default=False)
    parser.add_argument('--add_neighbors', action='store_true', default=True)
    parser.add_argument('--neighbor_num', type=int, default=2)
    parser.add_argument('--neighbor_token', type=str, default='[Neighbor]')
    parser.add_argument('--no_relation_token', type=str, default='[R_None]')
    # text encoder
    parser.add_argument('--lm_lr', type=float, default=1e-4, help='learning rate for language model')
    parser.add_argument('--lm_label_smoothing', type=float, default=0.8, help='label smoothing for language model')
    # struc encoder
    parser.add_argument('--kge_lr', type=float, default=7e-4)
    parser.add_argument('--kge_label_smoothing', type=float, default=0.8)
    parser.add_argument('--num_hidden_layers', type=int, default=6)
    parser.add_argument('--num_attention_heads', type=int, default=4)
    parser.add_argument('--input_dropout_prob', type=float, default=0.1, help='dropout before encoder')
    parser.add_argument('--context_dropout_prob', type=float, default=0.1, help='dropout for embeddings from neighbors')
    parser.add_argument('--attention_dropout_prob', type=float, default=0.3)
    parser.add_argument('--hidden_dropout_prob', type=float, default=0.1)
    parser.add_argument('--hidden_size', type=int, default=256)
    parser.add_argument('--intermediate_size', type=int, default=2048)
    parser.add_argument('--residual_dropout_prob', type=float, default=0.0)
    parser.add_argument('--initializer_range', type=float, default=0.02)
    # 2. unimportant parameters, only need to change when GPUs change
    parser.add_argument('--num_workers', type=int, default=8, help='num workers for Dataloader')
    parser.add_argument('--pin_memory', type=bool, default=False, help='pin memory')
    parser.add_argument('--scheme', type=str, default='mlp')
    # 3. convert to dict

    parser.add_argument('--contrastive_lr', type=float, default=1e-4, help='learning rate for contrastive model')
    parser.add_argument('--concatenate_lr', type=float, default=1e-4, help='learning rate for concatenate model')
    
    parser.add_argument('--use_amp',  action='store_true', default=True)
    parser.add_argument('--use_bert',  action='store_true', default=True)
    parser.add_argument('--use_transformer',  action='store_true', default=True)
    parser.add_argument('--use_joint_training',  action='store_true', default=True)
    parser.add_argument('--use_concatenate',  action='store_true', default=False)
    parser.add_argument('--use_contrastive',  action='store_true', default=True)
    parser.add_argument('--use_kgc',  action='store_true', default=True)
    parser.add_argument('--err_warmup_epochs', type=int, default=1)
    parser.add_argument('--use_logic', action='store_true', dest='use_logic', default=True,
                       help='使用逻辑模块')
    parser.add_argument('--no-use_logic', action='store_false', dest='use_logic',
                       help='禁用逻辑模块')
    parser.add_argument('--logic_version', type=str, default='learnable', 
                       choices=['enhanced', 'learnable'],
                       help='逻辑模块版本: enhanced(统计规则) 或 learnable(BERT语义+可学习)')
    parser.add_argument('--lambda_logic', type=float, default=0.1)
    parser.add_argument('--lambda_comm', type=float, default=0.1,
                       help='可学习社区模块异常分数权重')
    parser.add_argument('--penalty_T', type=float, default=2.0)
    parser.add_argument('--logic_lr', type=float, default=1e-4,
                       help='可学习逻辑模块学习率')
    parser.add_argument('--logic_bert_path', type=str, default='',
                       help='optional bert path for LearnableLogicScorer; if empty use model_path')
    parser.add_argument('--grad_accum_steps', type=int, default=1)
    # 可学习社区模块参数
    parser.add_argument('--use_learnable_community', action='store_true', dest='use_learnable_community', default=True,
                       help='使用可学习的社区模块')
    parser.add_argument('--no-use_learnable_community', action='store_false', dest='use_learnable_community',
                       help='禁用可学习社区模块')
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
    args = vars(args)

    
    root_path = os.path.dirname(__file__)
    # 1. tokenizer path
    args['tokenizer_path'] = os.path.join(root_path, 'checkpoints', 'bert-base-cased')
    # 2. model path
    if args['model_path'] == '':
        args['model_path'] = os.path.join(root_path, 'checkpoints', args['dataset'], 'bert-pretrained')

    # 3. data path
    args['data_path'] = os.path.join(root_path, 'dataset', args['dataset']) 

    args['complex'] = args['complex']

    args['anomaly_ratio'] = 0.05
    

    args['final_result_path'] = set_result_path(args,'final_result')
    # set random seed
    seed = 1
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    
    return args


def get_model_config(config):
    model_config = dict()
    model_config["hidden_size"] = config['hidden_size']
    model_config["num_hidden_layers"] = config['num_hidden_layers']
    model_config["num_attention_heads"] = config['num_attention_heads']
    model_config["input_dropout_prob"] = config['input_dropout_prob']
    model_config["attention_dropout_prob"] = config['attention_dropout_prob']
    model_config["hidden_dropout_prob"] = config['hidden_dropout_prob']
    model_config["residual_dropout_prob"] = config['residual_dropout_prob']
    model_config["context_dropout_prob"] = config['context_dropout_prob']
    model_config["initializer_range"] = config['initializer_range']
    model_config["intermediate_size"] = config['intermediate_size']

    model_config["vocab_size"] = config['vocab_size']
    model_config["num_relations"] = config['num_relations']

    model_config['device'] = config['device']
    return model_config



class CCATrainer:
    def __init__(self, config: dict):
        self.epoch = config['epoch']
        self.config = config

        tokenizer, self.train_dl,  self.label = self._load_dataset(config)
        self.model_config, self.text_model, self.struc_model, self.inter_classifier = self._load_model(config, tokenizer)

        self.final_result_path = config['final_result_path']

        self.return_all_layer = False
        
        opt3 = self.configure_optimizers(total_steps=len(self.train_dl)*self.epoch)
        self.joint_opt, self.joint_sche = opt3['optimizer'], opt3['scheduler']

        self.use_amp = bool(config['use_amp']) and str(config['device']).startswith('cuda') and torch.cuda.is_available()
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp) if self.use_amp else None
        self.low_degree = config['low_degree']
        self.struc_soft_label = None
        self.text_soft_label = None
        self.inter_soft_label = None
        self._init_error_detectors()
        self.anomaly_triple_set = set(self.data_module.lines.get('anomaly', []))
        self.logic_update_checked = False
        self.community_update_checked = False

    def _safe_float(self, x):
        if x is None:
            return None
        if isinstance(x, torch.Tensor):
            return float(x.detach().float().mean().item())
        return float(x)

    def _split_score_mean(self, scores, triples):
        normal_vals, anomaly_vals = [], []
        score_list = scores.detach().float().cpu().tolist()
        for s, tri in zip(score_list, triples):
            if tri in self.anomaly_triple_set:
                anomaly_vals.append(float(s))
            else:
                normal_vals.append(float(s))
        n_mean = float(np.mean(normal_vals)) if len(normal_vals) > 0 else None
        a_mean = float(np.mean(anomaly_vals)) if len(anomaly_vals) > 0 else None
        return n_mean, a_mean

    def _param_norm(self, params):
        sq = 0.0
        has = False
        for p in params:
            if p is None:
                continue
            v = p.detach().float()
            sq += torch.sum(v * v).item()
            has = True
        return float(np.sqrt(sq)) if has else None

    def _grad_norm(self, params):
        sq = 0.0
        has = False
        for p in params:
            if p is None or p.grad is None:
                continue
            g = p.grad.detach().float()
            sq += torch.sum(g * g).item()
            has = True
        return float(np.sqrt(sq)) if has else None

    def _params_delta_norm(self, pre_params, post_params):
        if pre_params is None or post_params is None or len(pre_params) != len(post_params):
            return None
        sq = 0.0
        for pre, post in zip(pre_params, post_params):
            d = post.detach().float() - pre.detach().float()
            sq += torch.sum(d * d).item()
        return float(np.sqrt(sq))

    def _load_dataset(self, config: dict):
        # 1. load tokenizer
        tokenizer_path = config['tokenizer_path']
        print(f'Loading Tokenizer from {tokenizer_path}')
        tokenizer = BertTokenizer.from_pretrained(tokenizer_path, do_basic_tokenize=False, use_fast = True)
        # 2. resize tokenizer, load datasets
        data_module = KGCDataModule(config, tokenizer, encode_text=True, encode_struc=True)
        config['low_degree'] = data_module.low_degree
        tokenizer = data_module.get_tokenizer()
        train_dl = data_module.get_train_dataloader()
        label = data_module.label
        self.data_module = data_module
        return tokenizer, train_dl,  label
        
    def _load_model(self, config: dict, tokenizer: BertTokenizer):

        text_encoder_path = config['model_path']
        print(f'Loading Bert from {text_encoder_path}')
        bert_encoder = BertForMaskedLM.from_pretrained(text_encoder_path)
        text_model = NBert(config, tokenizer, bert_encoder).to(config['device'])
        model_config = get_model_config(config)
        bert_encoder = Knowformer(model_config)
        struc_model = NFormer(config, bert_encoder).to(config['device'])
        inter_classifier = Inter_Classifier(config).to(config['device'])
        return model_config, text_model, struc_model, inter_classifier


    def _train_one_epoch(self, epoch):
        self.text_model.train()
        self.struc_model.train() 
        
        struc_output = list()
        text_output = list()
        if self.return_all_layer:
            struc_loss_info = {k: [] for k in range(6)}
        else:
            struc_loss_info = []
        text_loss_info = []
        inter_loss_info = []
        joint_loss_info = []
        all_inter_logits = []
        
        batch_struc_logits_score = []
        batch_text_logits_score = []
        # set soft label
        bert_soft_label = self.inter_soft_label
        transformer_soft_label = self.inter_soft_label
        inter_soft_label = self.inter_soft_label
        # kgc neighbor_label use kgc score rank
        neighbor_soft_label = self.struc_soft_label
        bar = tqdm(self.train_dl)
        threshold = 4
        # threshold = 0
        accum = int(self.config.get('grad_accum_steps', 1))
        self.joint_opt.zero_grad()

        # 轻量模块诊断统计（按 epoch 聚合后打印）
        stats = {
            'logic_sup_sum': 0.0, 'logic_sup_cnt': 0,
            'comm_rec_sum': 0.0, 'comm_rec_cnt': 0,
            'logic_n_sum': 0.0, 'logic_n_cnt': 0,
            'logic_a_sum': 0.0, 'logic_a_cnt': 0,
            'comm_n_sum': 0.0, 'comm_n_cnt': 0,
            'comm_a_sum': 0.0, 'comm_a_cnt': 0,
            'logic_param_sum': 0.0, 'logic_param_cnt': 0,
            'logic_grad_sum': 0.0, 'logic_grad_cnt': 0,
            'comm_param_sum': 0.0, 'comm_param_cnt': 0,
            'comm_grad_sum': 0.0, 'comm_grad_cnt': 0,
        }

        for batch_idx, batch_data in enumerate(bar):
            use_errors = epoch > self.config.get('err_warmup_epochs', 0)
            logic_supervision_loss = None
            community_loss = None
            if use_errors:
                logic_scores, comm_scores = self._compute_error_scores(batch_data)
                logic_n_mean, logic_a_mean = self._split_score_mean(logic_scores, batch_data['data'])
                comm_n_mean, comm_a_mean = self._split_score_mean(comm_scores, batch_data['data'])
                if logic_n_mean is not None:
                    stats['logic_n_sum'] += logic_n_mean
                    stats['logic_n_cnt'] += 1
                if logic_a_mean is not None:
                    stats['logic_a_sum'] += logic_a_mean
                    stats['logic_a_cnt'] += 1
                if comm_n_mean is not None:
                    stats['comm_n_sum'] += comm_n_mean
                    stats['comm_n_cnt'] += 1
                if comm_a_mean is not None:
                    stats['comm_a_sum'] += comm_a_mean
                    stats['comm_a_cnt'] += 1
            if epoch > threshold:
                batch_data['soft_labels'] = torch.tensor([bert_soft_label[code] for code in batch_data['code']])
            if use_errors:
                batch_data['soft_labels'] = self._apply_confidence_penalty(batch_data['soft_labels'], logic_scores, comm_scores)
            if self.scaler is not None:
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    text_batch_loss, text_info, text_logits, text_logits_score = self.text_model.training_step(batch_data, batch_idx)
            else:
                text_batch_loss, text_info, text_logits, text_logits_score= self.text_model.training_step(batch_data, batch_idx)
            text_loss_info += text_info
            batch_text_logits_score += text_logits_score

            if epoch > threshold:
                batch_data['soft_labels'] = torch.tensor([transformer_soft_label[code] for code in batch_data['code']])
            if use_errors:
                batch_data['soft_labels'] = self._apply_confidence_penalty(batch_data['soft_labels'], logic_scores, comm_scores)
            if False:
                # batch_data['neighbor_trustworthy'] = torch.tensor(list(map(lambda x:list(map(lambda i:0 if i == -1 else neighbor_soft_label[i], x)),batch_data['struc_neighbors_code'])))
                batch_data['head_neighbor_trustworthy'] = torch.tensor(list(map(lambda x:list(map(lambda i:0 if i == -1 else neighbor_soft_label[i], x)),batch_data['head_struc_neighbors_code'])))
                batch_data['tail_neighbor_trustworthy'] = torch.tensor(list(map(lambda x:list(map(lambda i:0 if i == -1 else neighbor_soft_label[i], x)),batch_data['tail_struc_neighbors_code'])))
            
            if self.scaler is not None:
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    struc_batch_loss, struc_info, struc_logits, struc_logits_score = self.struc_model.training_step(batch_data, self.return_all_layer)
            else:
                struc_batch_loss, struc_info, struc_logits, struc_logits_score = self.struc_model.training_step(batch_data,self.return_all_layer)
            if self.return_all_layer:
                for i in range(len(struc_info)):
                    struc_loss_info[i] += struc_info[i]
            else:
                struc_loss_info += struc_info
                batch_struc_logits_score += struc_logits_score


            if epoch>threshold :
                batch_data['soft_labels'] = torch.tensor([self.inter_soft_label[code] for code in batch_data['code']])
            if use_errors:
                batch_data['soft_labels'] = self._apply_confidence_penalty(batch_data['soft_labels'], logic_scores, comm_scores)
            if self.scaler is not None:
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    inter_batch_loss, inter_info, inter_logits = self.inter_classifier(text_logits, struc_logits, batch_data, text_logits_score, struc_logits_score)
            else:
                inter_batch_loss, inter_info, inter_logits = self.inter_classifier(text_logits, struc_logits, batch_data, text_logits_score, struc_logits_score)
            inter_loss_info += inter_info


            joint_batch_loss = text_batch_loss + struc_batch_loss + inter_batch_loss
            if use_errors:
                joint_batch_loss = joint_batch_loss + \
                    self.config.get('lambda_logic', 0.1) * logic_scores.mean() + \
                    self.config.get('lambda_comm', 0.1) * comm_scores.mean()
                
                # 添加可学习逻辑模块的自监督损失（为 MLP 提供直接训练信号）
                if self.config.get('use_logic', True) and hasattr(self, 'logic_scorer') and \
                        self.logic_scorer is not None and hasattr(self.logic_scorer, 'get_supervision_loss'):
                    logic_supervision_loss = self.logic_scorer.get_supervision_loss()
                    joint_batch_loss = joint_batch_loss + \
                        self.config.get('lambda_logic_supervision', 0.05) * logic_supervision_loss
                    ls = self._safe_float(logic_supervision_loss)
                    if ls is not None:
                        stats['logic_sup_sum'] += ls
                        stats['logic_sup_cnt'] += 1
                
                # 添加可学习社区模块的重构损失
                if self.config.get('use_learnable_community', True) and hasattr(self, 'learnable_community'):
                    triples = batch_data['data']
                    community_loss = self.learnable_community.get_reconstruction_loss(triples)
                    joint_batch_loss = joint_batch_loss + \
                        self.config.get('lambda_community', 0.1) * community_loss
                    cl = self._safe_float(community_loss)
                    if cl is not None:
                        stats['comm_rec_sum'] += cl
                        stats['comm_rec_cnt'] += 1
            
            if self.scaler is not None:
                self.scaler.scale(joint_batch_loss / accum).backward()
            else:
                (joint_batch_loss / accum).backward()

            # 梯度范数（按 batch 记录均值）
            if self.logic_scorer is not None and hasattr(self, 'logic_opt') and self.logic_opt is not None:
                logic_params = [p for p in self.logic_scorer.get_parameters() if p is not None and p.requires_grad]
                lg = self._grad_norm(logic_params)
                if lg is not None:
                    stats['logic_grad_sum'] += lg
                    stats['logic_grad_cnt'] += 1
            if hasattr(self, 'learnable_community') and self.learnable_community is not None and hasattr(self, 'community_opt'):
                comm_params = [p for p in self.learnable_community.parameters() if p.requires_grad]
                cg = self._grad_norm(comm_params)
                if cg is not None:
                    stats['comm_grad_sum'] += cg
                    stats['comm_grad_cnt'] += 1

            if (batch_idx + 1) % accum == 0:
                if self.scaler is not None:
                    self.scaler.unscale_(self.joint_opt)
                    self.scaler.step(self.joint_opt)
                    self.scaler.update()
                else:
                    self.joint_opt.step()
                
                # 更新可学习社区模块（如果使用单独的优化器）
                if self.config.get('use_learnable_community', True) and hasattr(self, 'community_opt'):
                    pre_comm = None
                    if (not self.community_update_checked) and hasattr(self, 'learnable_community') and self.learnable_community is not None:
                        pre_comm = [p.detach().clone() for p in self.learnable_community.parameters() if p.requires_grad]
                    self.community_opt.step()
                    self.community_opt.zero_grad()
                    if (not self.community_update_checked) and pre_comm is not None:
                        post_comm = [p.detach().clone() for p in self.learnable_community.parameters() if p.requires_grad]
                        delta = self._params_delta_norm(pre_comm, post_comm)
                        print(f"[ModuleDiag] first community update delta_l2={delta}")
                        self.community_update_checked = True
                
                # 更新可学习逻辑模块（如果启用且有优化器）
                if self.config.get('use_logic', True) and hasattr(self, 'logic_opt') and self.logic_opt is not None:
                    pre_logic = None
                    if (not self.logic_update_checked) and self.logic_scorer is not None:
                        pre_logic = [p.detach().clone() for p in self.logic_scorer.get_parameters() if p is not None and p.requires_grad]
                    self.logic_opt.step()
                    self.logic_opt.zero_grad()
                    if (not self.logic_update_checked) and pre_logic is not None:
                        post_logic = [p.detach().clone() for p in self.logic_scorer.get_parameters() if p is not None and p.requires_grad]
                        delta = self._params_delta_norm(pre_logic, post_logic)
                        print(f"[ModuleDiag] first logic update delta_l2={delta}")
                        self.logic_update_checked = True
                    # 使缓存失效，下次重新计算逻辑属性概率
                    if hasattr(self.logic_scorer, 'invalidate_cache'):
                        self.logic_scorer.invalidate_cache()

                # 参数范数（按优化步记录均值）
                if self.logic_scorer is not None and hasattr(self, 'logic_opt') and self.logic_opt is not None:
                    logic_params = [p for p in self.logic_scorer.get_parameters() if p is not None and p.requires_grad]
                    lp = self._param_norm(logic_params)
                    if lp is not None:
                        stats['logic_param_sum'] += lp
                        stats['logic_param_cnt'] += 1
                if hasattr(self, 'learnable_community') and self.learnable_community is not None and hasattr(self, 'community_opt'):
                    comm_params = [p for p in self.learnable_community.parameters() if p.requires_grad]
                    cp = self._param_norm(comm_params)
                    if cp is not None:
                        stats['comm_param_sum'] += cp
                        stats['comm_param_cnt'] += 1
                
                torch.cuda.empty_cache()
                self.joint_opt.zero_grad()
            
            # 周期性更新社区表示缓存
            if use_errors and self.config.get('use_learnable_community', True) and hasattr(self, 'learnable_community'):
                if batch_idx % self.config.get('community_update_freq', 100) == 0:
                    self.learnable_community.update_embeddings()
            
            # bar.set_description('contrastive loss: %f' %(inter_batch_loss.item()))
            if self.joint_sche is not None:
                self.joint_sche.step()
            joint_loss_info += inter_info

        def mean(s, c):
            return s / c if c > 0 else None

        diag = {
            'logic_sup': mean(stats['logic_sup_sum'], stats['logic_sup_cnt']),
            'comm_rec': mean(stats['comm_rec_sum'], stats['comm_rec_cnt']),
            'logic_n': mean(stats['logic_n_sum'], stats['logic_n_cnt']),
            'logic_a': mean(stats['logic_a_sum'], stats['logic_a_cnt']),
            'comm_n': mean(stats['comm_n_sum'], stats['comm_n_cnt']),
            'comm_a': mean(stats['comm_a_sum'], stats['comm_a_cnt']),
            'logic_param': mean(stats['logic_param_sum'], stats['logic_param_cnt']),
            'logic_grad': mean(stats['logic_grad_sum'], stats['logic_grad_cnt']),
            'comm_param': mean(stats['comm_param_sum'], stats['comm_param_cnt']),
            'comm_grad': mean(stats['comm_grad_sum'], stats['comm_grad_cnt']),
        }
        diag['logic_gap'] = (diag['logic_a'] - diag['logic_n']) if (diag['logic_a'] is not None and diag['logic_n'] is not None) else None
        diag['comm_gap'] = (diag['comm_a'] - diag['comm_n']) if (diag['comm_a'] is not None and diag['comm_n'] is not None) else None
        return text_loss_info, struc_loss_info, inter_loss_info, batch_text_logits_score, batch_struc_logits_score, diag
        
    

    def train(self):
        for i in range(1, self.epoch + 1):


            begin_time = time()
            text_loss_info, struc_loss_info, inter_loss_info, text_logits_score, struc_logits_score, diag = self._train_one_epoch(i)
            
                
            if self.low_degree:
                inter_rank = self.score_function2(text_logits_score, struc_logits_score, inter_loss_info)                                     
                inter_rank, self.inter_soft_label = self.update_soft_label(inter_rank, i)
                self.validate(inter_rank, i, self.final_result_path)
            else:
                inter_rank = self.score_function3(text_loss_info, struc_loss_info, inter_loss_info)                                     
                inter_rank, self.inter_soft_label = self.update_soft_label(inter_rank, i)
                self.validate(inter_rank, i, self.final_result_path)

            print(
                f"[ModuleDiag][Epoch {i}] "
                f"logic_sup={diag['logic_sup']} comm_recon={diag['comm_rec']} | "
                f"logic_gap(a-n)={diag['logic_gap']} comm_gap(a-n)={diag['comm_gap']} | "
                f"logic(normal/anomaly)={diag['logic_n']}/{diag['logic_a']} "
                f"comm(normal/anomaly)={diag['comm_n']}/{diag['comm_a']} | "
                f"logic(param/grad)={diag['logic_param']}/{diag['logic_grad']} "
                f"comm(param/grad)={diag['comm_param']}/{diag['comm_grad']}"
            )

    
    def score_function2(self, text_logits_score, struc_logits_score, inter_score=None,  equal =False):
        def takeSecond(elem):
            return elem[1]

   
        construction_score = {}
        text_logits_score = dict(text_logits_score)
        struc_logits_score = dict(struc_logits_score)
        
        for code in text_logits_score.keys():
            if inter_score!=None :
                construction_score[code] = - ( 0.2*struc_logits_score[code] + text_logits_score[code]) 
                   
        construction_score = list(construction_score.items())
        construction_score.sort(key = takeSecond,  reverse = True)
        
        inter_score.sort(key = takeSecond,  reverse = True)
        term = 0.005 * len(inter_score)
        contrastive_bias = 3
        inter_score = [(inter_score[i][0], 1/((int(i/(term) + contrastive_bias)**contrastive_bias ))) for i in range(len(inter_score))]        
        construction_score =  [(construction_score[i][0], 1/((int(i/(term)) + 1))) for i in range(len(construction_score))]
        
        final_score = {}
        inter_score = dict(inter_score)
        construction_score = dict(construction_score)
        for i in inter_score.keys():
            final_score[i] = inter_score[i] + construction_score[i]
        final_score = list(final_score.items())
        final_score.sort(key = takeSecond,  reverse = True)
        return final_score
    
    def score_function3(self, text_logits_score, struc_logits_score, inter_score=None,  equal =False):
        def takeSecond(elem):
            return elem[1]

        
        text_logits_score.sort(key = takeSecond, reverse =True)
        struc_logits_score.sort(key = takeSecond, reverse =True)
        
        inter_score.sort(key = takeSecond,  reverse = True)
        term = 0.005 * len(inter_score)
        contrastive_bias = 2
        struc_bias = 1.5
        inter_score = [(inter_score[i][0], 1/((int(i/(term))**contrastive_bias + 4))) for i in range(len(inter_score))]        
        text_score =  [(text_logits_score[i][0], 1/((int(i/(term)) + 1))) for i in range(len(text_logits_score))]
        struc_score =  [(struc_logits_score[i][0], 1/((int(i/(term))**struc_bias + 4))) for i in range(len(struc_logits_score))]
        
        final_score = {}
        inter_score = dict(inter_score)
        text_score = dict(text_score)
        struc_score = dict(struc_score)
        for i in inter_score.keys():
            final_score[i] = inter_score[i] + text_score[i] + struc_score[i]
        final_score = list(final_score.items())
        final_score.sort(key = takeSecond,  reverse = True)
        return final_score
    
    

    def validate(self, rank, epoch, path):
        truth = dict(self.label)
        correct_len = sum([x[0] for x in truth.values()])
        anomaly_len = len(rank) - correct_len
        print('len_anomaly:'+str(anomaly_len))
        topK = [0.001, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, \
        0.1, 0.11, 0.12, 0.13, 0.14, 0.15, 0.20, 0.30, 0.4, 0.5, 0.6,0.7,0.8]
        numK = list(map(int,topK*len(rank)))
        result_path = os.path.join(path, str(epoch)+'.txt')
        predict_path = os.path.join(path, str(epoch)+'_predict'+'.txt')

        with open(result_path,'w') as f:
            for top in topK:
                tp = 0
                fp = 0
                num_k = int (len(rank) * top)
                for i in range(num_k):
                    code = rank[i][0]
                    if truth[code][0] == 0:
                        tp = tp + 1
                    else:
                        fp = fp + 1
                recall = tp * 1.0 / anomaly_len
                precision = tp * 1.0 / num_k
                print('epoch: %d, Top%f: precision: %f, recall %f:' %(epoch, top, precision, recall))
                f.write('epoch: %d, Top%f: precision: %f, recall %f:\n' %(epoch, top, precision, recall))        
        signal = 0 
        with open(predict_path,'w') as f:
            for i in range(len(rank)):
                code = rank[i][0]
                if i == numK[signal]:
                    f.write('#' + '\t' + 'top' + '\t' + str(topK[signal]) + '\n')
                    signal = (signal+1) % len(numK)
                if truth[code][0] == 0:
                    triple = truth[code][1]
                    f.write('anomaly:\t' + triple[0] + '\t' + triple[1] + '\t' + triple[2] + '\n')
                else:
                    triple = truth[code][1]
                    f.write(triple[0] + '\t' + triple[1] + '\t' + triple[2] + '\n')
        return rank




    def update_soft_label(self, sample_loss, epoch):
        def takeSecond(elem):
            return elem[1]
        rank = []
        rank2 = []
        # normalization
        # delete the negative sample
        for loss in sample_loss:
            if loss[0] != -1:
                rank.append(loss)
        # rank by loss
        temperature = 1
        rank.sort(key = takeSecond,  reverse = True)
        t = 1
        loss_list = [loss[1] for loss in rank]

        x = list(np.random.normal(loc= 0.5, scale=1, size=(len(loss_list))))
        x.sort(reverse = True)
        # weight_list =1- t * (loss_list-np.min(loss_list))/(np.max(loss_list)-np.min(loss_list))
        weight_list =1- t * (x-np.min(x))/(np.max(x)-np.min(x))
        

        soft_label = {key: 0 for key in range(len(sample_loss))}
        term = int(0.01 * len(rank))
        for i in range(len(rank)):
            code = rank[i][0]
            weight = 1- 1/(int(i/term) + 1)
            soft_label[code] =  weight
        # for i in tqdm()
        soft_label[-1] = 0
        return rank, soft_label 

    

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
        
        final_param = []
        text_encoder_param = self.text_model.get_parameters()
        struc_encoder_param = self.struc_model.get_parameters()

        inter_classifier_param = self.inter_classifier.get_parameters()
        final_param = itertools.chain(text_encoder_param, struc_encoder_param, inter_classifier_param)

        return final_param


    def main(self):
        self.train()

    def _init_error_detectors(self):
        lines = self.data_module.lines
        relations = self.data_module.relations  # 关系信息字典
        
        # 初始化逻辑模块（可选）
        if self.config.get('use_logic', True):
            logic_version = self.config.get('logic_version', 'learnable')
            
            if logic_version == 'learnable':
                # 使用可学习逻辑模块（BERT语义 + 统计特征 → MLP预测软逻辑属性）
                bert_path = self.config.get('logic_bert_path') or self.config.get('model_path') or self.config.get('tokenizer_path')
                print(f"[CCATrainer] Initializing LearnableLogicScorer with BERT from {bert_path}")
                
                self.logic_scorer = LearnableLogicScorer(
                    lines=lines,
                    relation_info=relations,
                    bert_path=bert_path,
                    device='cpu',
                    temperature=self.config.get('penalty_T', 2.0),
                    freeze_bert=True  # 冻结BERT，只训练MLP
                )
                
                # 可学习逻辑模块的优化器
                self.logic_opt = torch.optim.Adam(
                    self.logic_scorer.get_parameters(),
                    lr=self.config.get('logic_lr', 1e-4)
                )
                print("[CCATrainer] LearnableLogicScorer initialized (trainable)")
            else:
                # 使用增强版统计逻辑模块（基于规则）
                self.logic_scorer = EnhancedLogicScorer(
                    lines, 
                    temperature=self.config.get('penalty_T', 2.0), 
                    device='cpu'
                )
                self.logic_opt = None
                print("[CCATrainer] EnhancedLogicScorer initialized (rule-based)")
        else:
            self.logic_scorer = None
            self.logic_opt = None
            print("[CCATrainer] Logic scorer disabled")
        
        # 初始化可学习社区模块（替代静态社区模块）
        if self.config.get('use_learnable_community', True):
            # 构建 entity2idx 映射
            entities = list(self.data_module.entities)
            entity2idx = {e: i for i, e in enumerate(entities)}
            
            # 解析隐藏层维度
            hidden_dims_str = self.config.get('community_hidden_dims', '256,128,64')
            if isinstance(hidden_dims_str, str):
                hidden_dims = [int(x) for x in hidden_dims_str.split(',')]
            else:
                hidden_dims = hidden_dims_str
            
            print("[CCATrainer] Initializing learnable community module...")
            self.learnable_community = LearnableCommunityModule(
                triples=lines,
                entity2idx=entity2idx,
                hidden_dims=hidden_dims,
                latent_dim=self.config.get('community_latent_dim', 32),
                device='cpu'
            )
            
            # 使用单独的优化器
            self.community_opt = torch.optim.Adam(
                self.learnable_community.parameters(),
                lr=self.config.get('community_lr', 1e-3)
            )
            print(f"[CCATrainer] Learnable community module initialized with latent_dim={self.config.get('community_latent_dim', 32)}")

    def _compute_error_scores(self, batch_data):
        # batch_data['data'] 是 [(h, r, t), ...] 格式的三元组列表
        triples = batch_data['data']
        
        # 计算逻辑分数（如果启用）
        if self.logic_scorer is not None:
            logic_scores = self.logic_scorer.score_batch(triples)
        else:
            # 如果禁用逻辑模块，返回全 0 分数
            logic_scores = torch.zeros(len(triples), device=self.config['device'])
        
        # 社区分数：使用可学习社区模块或返回 0
        if hasattr(self, 'learnable_community') and self.learnable_community is not None:
            comm_scores = self.learnable_community.compute_anomaly_scores(triples)
        else:
            comm_scores = torch.zeros(len(triples), device=self.config['device'])
        
        # detach 确保不参与主模型的梯度计算
        return logic_scores.detach(), comm_scores.detach()

    def _apply_confidence_penalty(self, base_conf, logic_scores, comm_scores):
        """
        应用约束惩罚到置信度
        改进：使用加法融合 + 非线性映射，对单一约束违反也有惩罚
        """
        dev = self.config['device']
        # 确保 base_conf 是 tensor
        if not isinstance(base_conf, torch.Tensor):
            base_conf = torch.tensor(base_conf, dtype=torch.float32)
        
        logic_scores = logic_scores.to(dev)
        comm_scores = comm_scores.to(dev)
        
        # 融合策略：非归一化加权求和，避免 lambda_logic 与 lambda_comm 互相影响
        lambda_logic = self.config.get('lambda_logic', 0.1)
        lambda_comm = self.config.get('lambda_comm', 0.1)
        
        # 直接加权组合：两项权重完全独立
        combined_penalty = lambda_logic * logic_scores + lambda_comm * comm_scores
        
        # 使用指数衰减映射，惩罚越大，衰减越多
        # penalty=0 -> multiplier=1, penalty=1 -> multiplier≈0.37
        penalty_multiplier = torch.exp(-combined_penalty)
        
        c_new = base_conf.to(dev) * penalty_multiplier
        return torch.clamp(c_new, min=1e-4)


if __name__ == '__main__':
    config = get_args()
    trainer = CCATrainer(config)
    trainer.main()

