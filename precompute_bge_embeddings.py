"""
预计算实体嵌入：使用 BGE-M3 编码所有实体描述，保存为 PyTorch tensor。
运行一次即可，后续训练直接加载。

用法:
    python precompute_bge_embeddings.py --dataset fb15k-237
    python precompute_bge_embeddings.py --dataset wn18rr
    python precompute_bge_embeddings.py --dataset fb15k-237 --bge_model_path /path/to/local/bge-m3
"""

import os
import json
import argparse
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


def get_args():
    parser = argparse.ArgumentParser(description='Pre-compute entity embeddings with BGE-M3')
    parser.add_argument('--dataset', type=str, default='fb15k-237',
                        choices=['fb15k-237', 'wn18rr'],
                        help='Dataset name')
    parser.add_argument('--bge_model_path', type=str, default='BAAI/bge-m3',
                        help='BGE-M3 model path (HuggingFace ID or local path)')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='Batch size for encoding')
    parser.add_argument('--max_length', type=int, default=256,
                        help='Max sequence length for BGE-M3 tokenizer')
    parser.add_argument('--device', type=str, default='cuda:0',
                        help='Device for encoding')
    return parser.parse_args()


def load_entities(data_path):
    """加载实体信息，按 token_id 顺序排列（与 dataset.py 中 read_support 一致）"""
    entity_path = os.path.join(data_path, 'support', 'entity.json')
    entities_raw = json.load(open(entity_path, 'r', encoding='utf-8'))

    entity_list = []
    for idx, e in enumerate(entities_raw):
        raw_name = entities_raw[e]['name']
        desc = entities_raw[e]['desc']
        entity_list.append({
            'id': e,
            'token_id': idx,
            'raw_name': raw_name,
            'desc': desc,
        })

    return entity_list


def encode_entities(entity_list, model, tokenizer, batch_size, max_length, device):
    """用 BGE-M3 编码所有实体描述"""
    # 构造输入文本
    texts = [f"{ent['raw_name']}: {ent['desc']}" for ent in entity_list]

    all_embeddings = []
    model.eval()

    for i in tqdm(range(0, len(texts), batch_size), desc='Encoding entities'):
        batch_texts = texts[i:i + batch_size]
        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt'
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            # Mean pooling with attention mask (BGR-M3 best practice, consistent with logic_scorer)
            token_embeddings = outputs.last_hidden_state  # [B, seq_len, 1024]
            attention_mask = inputs['attention_mask'].unsqueeze(-1).to(token_embeddings.dtype)  # [B, seq_len, 1]
            masked_embeddings = token_embeddings * attention_mask
            sum_embeddings = masked_embeddings.sum(dim=1)  # [B, 1024]
            token_count = attention_mask.sum(dim=1).clamp(min=1e-8)  # [B, 1]
            batch_emb = sum_embeddings / token_count  # [B, 1024]
            # L2 normalize
            batch_emb = F.normalize(batch_emb.float(), p=2, dim=1)

        all_embeddings.append(batch_emb.cpu())

    embeddings = torch.cat(all_embeddings, dim=0)  # [num_entities, 1024]
    return embeddings


def main():
    args = get_args()
    root_path = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(root_path, 'dataset', args.dataset)
    save_dir = os.path.join(root_path, 'checkpoints', args.dataset)

    print(f'Dataset: {args.dataset}')
    print(f'BGE model: {args.bge_model_path}')
    print(f'Data path: {data_path}')

    # 1. 加载实体
    entity_list = load_entities(data_path)
    print(f'Loaded {len(entity_list)} entities')

    # 2. 加载 BGE-M3
    print(f'Loading BGE-M3 from {args.bge_model_path}...')
    tokenizer = AutoTokenizer.from_pretrained(args.bge_model_path)
    model = AutoModel.from_pretrained(args.bge_model_path, torch_dtype=torch.float16)
    model = model.to(args.device)
    model.eval()
    print('BGE-M3 loaded')

    # 3. 编码实体
    embeddings = encode_entities(
        entity_list, model, tokenizer,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=args.device
    )
    print(f'Embeddings shape: {embeddings.shape}')  # [num_entities, 1024]

    # 4. 保存
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, 'bge_entity_embeddings.pt')
    entity_ids = [ent['id'] for ent in entity_list]
    torch.save({
        'embeddings': embeddings,
        'entity_ids': entity_ids,
        'model_name': args.bge_model_path,
        'embedding_dim': embeddings.shape[1],
    }, save_path)
    print(f'Saved to {save_path}')
    print(f'Size: {os.path.getsize(save_path) / 1024 / 1024:.1f} MB')


if __name__ == '__main__':
    main()
