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
# 社区异常检测模块（跨社区转移概率）
from community_module.enhanced_community_scorer import EnhancedCommunityScorer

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
    parser.add_argument('--epoch', type=int, default=12, help='epoch')
    parser.add_argument('--batch_size', type=int, default=512, help='batch size')
    parser.add_argument('--device', type=str, default='cuda:3', help='select a gpu like cuda:0')
    parser.add_argument('--dataset', type=str, default='fb15k-237', help='select a dataset: fb15k-237 or wn18rr')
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
    parser.add_argument('--num_workers', type=int, default=1, help='num workers for Dataloader')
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
    parser.add_argument('--grad_accum_steps', type=int, default=1)
    # 社区异常检测模块参数
    parser.add_argument('--use_community', action='store_true', dest='use_community', default=True,
                       help='使用社区异常检测模块')
    parser.add_argument('--no-use_community', action='store_false', dest='use_community',
                       help='禁用社区异常检测模块')
    parser.add_argument('--num_communities', type=int, default=16,
                       help='社区数量（用于跨社区转移概率矩阵）')
    parser.add_argument('--community_method', type=str, default='relational_kmeans',
                       choices=['relational_kmeans', 'degree_bucket'],
                       help='社区划分方法：relational_kmeans（关系分布+K-Means，语义社区，默认）'
                            ' 或 degree_bucket（度数分桶+标签传播，旧方法）')
    # BGE-M3 text encoder (替代 BERT)
    parser.add_argument('--use_bge', action='store_true', default=False,
                       help='使用 BGE-M3 替代 BERT 作为文本编码器')
    parser.add_argument('--bge_model_path', type=str, default='BAAI/bge-m3',
                       help='BGE-M3 模型路径 (HuggingFace ID 或本地路径)')
    parser.add_argument('--bge_max_seq_length', type=int, default=128,
                       help='BGE-M3 最大序列长度')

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

    args['complex'] = 'mixture_anomaly_v6'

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
        
        self.scaler = torch.amp.GradScaler('cuda') if config['use_amp'] else None
        self.low_degree = config['low_degree']
        self.struc_soft_label = None
        self.text_soft_label = None
        self.inter_soft_label = None
        self._init_error_detectors()

    def _load_dataset(self, config: dict):
        # 1. load tokenizer (BERT tokenizer is still needed for structural vocab)
        tokenizer_path = config['tokenizer_path']
        print(f'Loading Tokenizer from {tokenizer_path}')
        tokenizer = BertTokenizer.from_pretrained(tokenizer_path, do_basic_tokenize=False, use_fast = True)

        # 2. load BGE tokenizer if using BGE-M3
        bge_tokenizer = None
        if config.get('use_bge', False):
            from transformers import AutoTokenizer
            print(f'Loading BGE tokenizer from {config["bge_model_path"]}')
            bge_tokenizer = AutoTokenizer.from_pretrained(config['bge_model_path'])

        # 3. resize tokenizer, load datasets
        data_module = KGCDataModule(config, tokenizer, bge_tokenizer=bge_tokenizer,
                                    encode_text=True, encode_struc=True)
        config['low_degree'] = data_module.low_degree
        tokenizer = data_module.get_tokenizer()
        train_dl = data_module.get_train_dataloader()
        label = data_module.label
        self.data_module = data_module
        return tokenizer, train_dl,  label

    def _load_model(self, config: dict, tokenizer: BertTokenizer):
        if config.get('use_bge', False):
            # === BGE-M3 mode ===
            from transformers import AutoModel, AutoTokenizer
            from Code.models.nbertbge import NBertBGE

            bge_model_path = config['bge_model_path']
            print(f'Loading BGE-M3 from {bge_model_path}')
            bge_model = AutoModel.from_pretrained(bge_model_path, dtype=torch.float16)
            bge_model.eval()
            for p in bge_model.parameters():
                p.requires_grad = False
            bge_tokenizer = AutoTokenizer.from_pretrained(bge_model_path)

            # Load pre-computed entity embeddings
            root_path = os.path.dirname(os.path.abspath(__file__))
            emb_path = os.path.join(root_path, 'checkpoints', config['dataset'],
                                    'bge_entity_embeddings.pt')
            print(f'Loading entity embeddings from {emb_path}')
            entity_data = torch.load(emb_path, map_location='cpu')
            entity_embeddings = entity_data['embeddings']
            print(f'Entity embeddings shape: {entity_embeddings.shape}')

            text_model = NBertBGE(config, bge_tokenizer, bge_model,
                                  entity_embeddings).to(config['device'])
        else:
            # === Original BERT mode ===
            text_encoder_path = config['model_path']
            print(f'Loading Bert from {text_encoder_path}')
            bert_encoder = BertForMaskedLM.from_pretrained(text_encoder_path)
            text_model = NBert(config, tokenizer, bert_encoder).to(config['device'])

        # Structural model and inter_classifier are always the same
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
        # 存储逻辑和社区异常分数（用于最终排名）
        logic_score_info = []
        comm_score_info = []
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
        for batch_idx, batch_data in enumerate(bar):
            use_errors = epoch > self.config.get('err_warmup_epochs', 0)
            if use_errors:
                logic_scores, comm_scores = self._compute_error_scores(batch_data)
                # 按 code 累积异常分数，用于最终排名
                codes = batch_data['code']
                logic_score_info += [(c, s.item()) for c, s in zip(codes, logic_scores)]
                comm_score_info  += [(c, s.item()) for c, s in zip(codes, comm_scores)]
            if epoch > threshold:
                batch_data['soft_labels'] = torch.tensor([bert_soft_label[code] for code in batch_data['code']])
            if use_errors:
                batch_data['soft_labels'] = self._apply_confidence_penalty(batch_data['soft_labels'], logic_scores, comm_scores)
            if self.scaler is not None:
                with torch.amp.autocast('cuda'):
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
                with torch.amp.autocast('cuda'):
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
                with torch.amp.autocast('cuda'):
                    inter_batch_loss, inter_info, inter_logits = self.inter_classifier(text_logits, struc_logits, batch_data, text_logits_score, struc_logits_score)
            else:
                inter_batch_loss, inter_info, inter_logits = self.inter_classifier(text_logits, struc_logits, batch_data, text_logits_score, struc_logits_score)
            inter_loss_info += inter_info


            joint_batch_loss = text_batch_loss + struc_batch_loss + inter_batch_loss
            if use_errors:
                # 仅添加可学习逻辑模块的自监督损失（为 MLP 提供直接训练信号）
                # 注意：logic_scores/comm_scores 已 detach，不能直接用于梯度传递，
                # 因此去除 lambda_logic * logic_scores.mean() 等无效常量项
                if self.config.get('use_logic', True) and hasattr(self, 'logic_scorer') and \
                        self.logic_scorer is not None and hasattr(self.logic_scorer, 'get_supervision_loss'):
                    logic_supervision_loss = self.logic_scorer.get_supervision_loss()
                    joint_batch_loss = joint_batch_loss + \
                        self.config.get('lambda_logic_supervision', 0.05) * logic_supervision_loss
            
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
                
                # 更新可学习逻辑模块（如果启用且有优化器）
                if self.config.get('use_logic', True) and hasattr(self, 'logic_opt') and self.logic_opt is not None:
                    self.logic_opt.step()
                    self.logic_opt.zero_grad()
                    # 使缓存失效，下次重新计算逻辑属性概率
                    if hasattr(self.logic_scorer, 'invalidate_cache'):
                        self.logic_scorer.invalidate_cache()
                
                torch.cuda.empty_cache()
                self.joint_opt.zero_grad()
                if self.joint_sche is not None:
                    self.joint_sche.step()
            
            # bar.set_description('contrastive loss: %f' %(inter_batch_loss.item()))
            joint_loss_info += inter_info
        return text_loss_info, struc_loss_info, inter_loss_info, batch_text_logits_score, batch_struc_logits_score, logic_score_info, comm_score_info
        
    

    def train(self):
        for i in range(1, self.epoch + 1):


            begin_time = time()
            text_loss_info, struc_loss_info, inter_loss_info, text_logits_score, struc_logits_score, logic_score_info, comm_score_info = self._train_one_epoch(i)
            
                
            if self.low_degree:
                inter_rank = self.score_function2(text_logits_score, struc_logits_score, inter_loss_info, logic_score_info, comm_score_info)                                     
                inter_rank, self.inter_soft_label = self.update_soft_label(inter_rank, i)
                self.validate(inter_rank, i, self.final_result_path)
            else:
                inter_rank = self.score_function3(text_loss_info, struc_loss_info, inter_loss_info, logic_score_info, comm_score_info)                                     
                inter_rank, self.inter_soft_label = self.update_soft_label(inter_rank, i)
                self.validate(inter_rank, i, self.final_result_path)

    
    def score_function2(self, text_logits_score, struc_logits_score, inter_score=None,
                        logic_score_info=None, comm_score_info=None, equal=False):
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

        # 融合逻辑和社区异常分数（基于排名的融合，与模型分数量纲一致）
        if logic_score_info:
            final_score = self._fuse_auxiliary_scores(final_score, logic_score_info, comm_score_info, term)

        final_score = list(final_score.items())
        final_score.sort(key = takeSecond,  reverse = True)
        return final_score
    
    def score_function3(self, text_logits_score, struc_logits_score, inter_score=None,
                        logic_score_info=None, comm_score_info=None, equal=False):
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

        # 融合逻辑和社区异常分数（基于排名的融合，与模型分数量纲一致）
        if logic_score_info:
            final_score = self._fuse_auxiliary_scores(final_score, logic_score_info, comm_score_info, term)

        final_score = list(final_score.items())
        final_score.sort(key = takeSecond,  reverse = True)
        return final_score

    def _fuse_auxiliary_scores(self, final_score, logic_score_info, comm_score_info, term):
        """
        将逻辑和社区异常分数融合进最终排名。

        采用与主模型评分函数相同的倒序桶排名（Bucket-based Reciprocal Rank Fusion）
        将异常分数转换为排名权重再叠加，保证量纲一致性：
          term_x = max(int(0.005 * N), 1)  —— 每个桶的步长（约 200 个桶，与 score_function3 一致）
          rank_weight(i) = 1 / (int(i / term_x) + 1)  —— 同桶内同分，高排名同桶得更大权重

        lambda_logic / lambda_comm 控制融合强度，与置信度惩罚中的超参同名复用。
        """
        def takeSecond(elem):
            return elem[1]

        lambda_logic = self.config.get('lambda_logic', 0.1)
        lambda_comm  = self.config.get('lambda_comm', 0.1)

        if lambda_logic > 0 and logic_score_info:
            # 高分 = 高异常概率，逻辑异常分倒序排列后取排名权重
            logic_sorted = sorted(logic_score_info, key=takeSecond, reverse=True)
            term_l = max(int(0.005 * len(logic_sorted)), 1)
            for idx, (code, _) in enumerate(logic_sorted):
                if code in final_score:
                    final_score[code] += lambda_logic * (1.0 / (int(idx / term_l) + 1))

        if lambda_comm > 0 and comm_score_info:
            comm_sorted = sorted(comm_score_info, key=takeSecond, reverse=True)
            term_c = max(int(0.005 * len(comm_sorted)), 1)
            for idx, (code, _) in enumerate(comm_sorted):
                if code in final_score:
                    final_score[code] += lambda_comm * (1.0 / (int(idx / term_c) + 1))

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
                # 使用可学习逻辑模块（文本语义 + 统计特征 → MLP预测软逻辑属性）
                use_bge_for_logic = self.config.get('use_bge', False)
                logic_text_backend = 'bge' if use_bge_for_logic else 'bert'
                if use_bge_for_logic:
                    logic_text_model_path = self.config.get('bge_model_path')
                else:
                    logic_text_model_path = self.config.get('tokenizer_path')

                print(
                    f"[CCATrainer] Initializing LearnableLogicScorer with "
                    f"{logic_text_backend.upper()} from {logic_text_model_path}"
                )
                
                self.logic_scorer = LearnableLogicScorer(
                    lines=lines,
                    relation_info=relations,
                    bert_path=self.config.get('tokenizer_path'),
                    device='cpu',
                    temperature=self.config.get('penalty_T', 2.0),
                    freeze_bert=True,  # 冻结文本编码器，只训练MLP
                    text_backend=logic_text_backend,
                    text_model_path=logic_text_model_path,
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
        
        # 初始化社区异常检测模块（跨社区转移概率）
        if self.config.get('use_community', True):
            method = self.config.get('community_method', 'relational_kmeans')
            print(f"[CCATrainer] Initializing EnhancedCommunityScorer (method={method})...")
            self.community_scorer = EnhancedCommunityScorer(
                lines=lines,
                num_communities=self.config.get('num_communities', 16),
                device='cpu',
                community_method=method
            )
            print(f"[CCATrainer] EnhancedCommunityScorer initialized with "
                  f"{self.config.get('num_communities', 16)} communities, method={method}")

    def _compute_error_scores(self, batch_data):
        # batch_data['data'] 是 [(h, r, t), ...] 格式的三元组列表
        triples = batch_data['data']
        
        # 计算逻辑分数（如果启用）
        if self.logic_scorer is not None:
            logic_scores = self.logic_scorer.score_batch(triples)
        else:
            # 如果禁用逻辑模块，返回全 0 分数
            logic_scores = torch.zeros(len(triples), device=self.config['device'])
        
        # 社区分数：使用跨社区转移概率异常检测
        if hasattr(self, 'community_scorer') and self.community_scorer is not None:
            comm_scores = self.community_scorer.score_batch(triples)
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
        
        # 改进的融合策略：加权组合，单一违反也有效果
        # combined_penalty 范围在 [0, 1]
        lambda_logic = self.config.get('lambda_logic', 0.1)
        lambda_comm = self.config.get('lambda_comm', 0.1)
        
        # 归一化权重
        total_weight = lambda_logic + lambda_comm + 1e-10
        w_logic = lambda_logic / total_weight
        w_comm = lambda_comm / total_weight
        
        # 加权组合惩罚（改为加法融合，对单一约束违反更敏感）
        combined_penalty = w_logic * logic_scores + w_comm * comm_scores
        
        # 使用指数衰减映射，惩罚越大，衰减越多
        # penalty=0 -> multiplier=1, penalty=1 -> multiplier≈0.37
        penalty_multiplier = torch.exp(-combined_penalty)
        
        c_new = base_conf.to(dev) * penalty_multiplier
        return torch.clamp(c_new, min=1e-4)


if __name__ == '__main__':
    config = get_args()
    trainer = CCATrainer(config)
    trainer.main()

