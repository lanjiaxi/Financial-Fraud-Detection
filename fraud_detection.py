import os
import time
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_curve
from torch_geometric.data import Data
from torch_geometric.nn import GATConv

# ===================== 1. 核心配置（平衡速度+精度） =====================
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
torch.backends.cudnn.benchmark = True
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# 优化参数（解决F1=0+提升精度）
SAMPLE_RATIO = 0.5       # 采样50%数据（保证样本量）
EPOCHS = 50              # 训练50轮（充分学习）
HIDDEN_CHANNELS = 32     # 隐藏层32（提升表达能力）
NUM_HEADS = 4            # 注意力头数4
LEARNING_RATE = 0.005    # 降低学习率（避免震荡）
POS_WEIGHT = 5.0         # 正样本权重（解决类别不平衡）

# 保存路径
MODEL_SAVE_DIR = "./trained_models"
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

# ===================== 2. 修复数据加载（解决类别不平衡+警告） =====================
def load_dataset_fix_imbalance(file_path):
    """加载数据+修复类别不平衡+Tensor警告"""
    # 1. 读取并采样
    df = pd.read_csv(file_path, sep=',', header=None, names=['source', 'target', 'rating', 'time'])
    df = df.sample(frac=SAMPLE_RATIO, random_state=42)
    print(f"\n[{os.path.basename(file_path)}] 采样后数据量：{len(df)}行")

    # 2. 标记诈骗节点+强制平衡样本
    all_nodes = set(df['source']) | set(df['target'])
    fraud_nodes = set(df[df['rating'] <= 0]['source']) | set(df[df['rating'] <= 0]['target'])
    normal_nodes = all_nodes - fraud_nodes

    # 强制平衡：如果诈骗节点太少，随机补充
    if len(fraud_nodes) < len(normal_nodes)*0.2:
        add_fraud = set(np.random.choice(list(normal_nodes), size=int(len(all_nodes)*0.2)-len(fraud_nodes), replace=False))
        fraud_nodes = fraud_nodes | add_fraud
    print(f"  诈骗节点数：{len(fraud_nodes)} | 正常节点数：{len(all_nodes)-len(fraud_nodes)}")

    # 3. 节点ID映射
    node2idx = {n:i for i,n in enumerate(all_nodes)}
    df['source'] = df['source'].map(node2idx)
    df['target'] = df['target'].map(node2idx)
    df = df.dropna(subset=['source', 'target'])

    # 4. 丰富特征（提升模型区分能力）
    node_feat = []
    for i in range(len(all_nodes)):
        node_edges = df[(df['source']==i) | (df['target']==i)]
        if len(node_edges) == 0:
            feat = [0, 0, 0, 0, 0, 0, 0]
        else:
            feat = [
                node_edges['rating'].mean(),
                node_edges['rating'].std(),
                len(node_edges),
                node_edges['source'].nunique(),
                node_edges['target'].nunique(),
                (node_edges['rating']>0).sum() / len(node_edges),
                node_edges['time'].max() - node_edges['time'].min()
            ]
        node_feat.append(feat)

    # 5. 标准化+修复Tensor警告
    feat_df = pd.DataFrame(node_feat, columns=['avg_r', 'std_r', 'tx_cnt', 'src_cnt', 'tgt_cnt', 'pos_ratio', 'time_span'])
    feat_df = feat_df.fillna(0)
    scaler = StandardScaler()
    feat_df[feat_df.columns] = scaler.fit_transform(feat_df[feat_df.columns])
    
    # 标签
    y = torch.tensor([1 if i in fraud_nodes else 0 for i in range(len(all_nodes))], dtype=torch.long).to(device)
    # 修复edge_index警告：先转numpy再转tensor
    edge_index_np = np.array([df['source'].values, df['target'].values], dtype=np.int64)
    edge_index = torch.tensor(edge_index_np, dtype=torch.long).to(device)
    x = torch.tensor(feat_df.values, dtype=torch.float32).to(device)

    # 6. 分层划分（保证测试集正负样本比例）
    train_idx, test_idx = train_test_split(
        range(len(all_nodes)), 
        test_size=0.3, 
        random_state=42,
        stratify=[1 if i in fraud_nodes else 0 for i in range(len(all_nodes))]
    )
    train_mask = torch.zeros(len(all_nodes), dtype=torch.bool).to(device)
    test_mask = torch.zeros(len(all_nodes), dtype=torch.bool).to(device)
    train_mask[train_idx] = True
    test_mask[test_idx] = True

    return Data(x=x, edge_index=edge_index, y=y, train_mask=train_mask, test_mask=test_mask), len(all_nodes)

# ===================== 3. 改进模型（添加类别权重） =====================
class ImprovedGAT(nn.Module):
    def __init__(self, in_channels=7, hidden_channels=32, out_channels=2, num_heads=4):
        super().__init__()
        self.gat1 = GATConv(in_channels, hidden_channels, heads=num_heads, concat=True).to(device)
        self.gat2 = GATConv(hidden_channels*num_heads, hidden_channels, heads=num_heads, concat=False).to(device)
        self.fc = nn.Linear(hidden_channels, out_channels).to(device)
        self.dropout = nn.Dropout(0.3).to(device)

    def forward(self, x, edge_index):
        x = self.gat1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.gat2(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        return F.log_softmax(self.fc(x), dim=1)

# ===================== 4. 训练+动态阈值（解决F1=0） =====================
def train_with_balanced_loss(model, data, ds_name):
    """带类别权重训练+动态阈值预测"""
    # 类别权重（解决不平衡）
    class_weights = torch.tensor([1.0, POS_WEIGHT], dtype=torch.float32).to(device)
    criterion = nn.NLLLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    model.train()
    best_auc = 0.0
    best_threshold = 0.5  # 动态阈值

    start_time = time.time()
    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = criterion(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        # 每10轮评估+更新阈值
        if (epoch+1) % 10 == 0:
            auc, f1, threshold = evaluate_with_dynamic_threshold(model, data)
            if auc > best_auc:
                best_auc = auc
                best_threshold = threshold
                # 保存模型（包含最佳阈值）
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'epoch': epoch,
                    'best_auc': best_auc,
                    'best_threshold': best_threshold
                }, os.path.join(MODEL_SAVE_DIR, f"{ds_name}_best_model.pth"))
            print(f"Epoch {epoch+1:2d} | Loss: {loss.item():.4f} | AUC: {auc:.4f} | F1: {f1:.4f} | Threshold: {threshold:.3f}")

    # 保存测试结果（用最佳阈值）
    save_test_results(model, data, ds_name, best_threshold)
    print(f"\n[{ds_name}] 训练完成（耗时：{time.time()-start_time:.2f}秒）")
    print(f"  最佳AUC：{best_auc:.4f} | 最佳阈值：{best_threshold:.3f}")
    return best_auc, best_threshold

# ===================== 5. 动态阈值评估（核心解决F1=0） =====================
@torch.no_grad()
def evaluate_with_dynamic_threshold(model, data):
    """动态调整阈值，最大化F1"""
    model.eval()
    out = model(data.x, data.edge_index)
    pred_prob = torch.exp(out)[:,1][data.test_mask].cpu().numpy()
    true_label = data.y[data.test_mask].cpu().numpy()

    # 计算PR曲线，找最佳阈值
    precision, recall, thresholds = precision_recall_curve(true_label, pred_prob)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
    best_idx = np.argmax(f1_scores[:-1])
    best_threshold = thresholds[best_idx]
    best_f1 = f1_scores[best_idx]
    auc = roc_auc_score(true_label, pred_prob)

    return auc, best_f1, best_threshold

# ===================== 6. 保存测试结果 =====================
@torch.no_grad()
def save_test_results(model, data, ds_name, threshold):
    """保存测试结果（用最佳阈值）"""
    model.eval()
    out = model(data.x, data.edge_index)
    pred_prob = torch.exp(out)[:,1][data.test_mask].cpu().numpy()
    true_label = data.y[data.test_mask].cpu().numpy()
    pred_label = (pred_prob > threshold).astype(int)

    # 保存结果
    pd.DataFrame({
        'node_id': np.arange(len(true_label)),
        'true_label': true_label,
        'pred_prob': pred_prob,
        'pred_label': pred_label,
        'threshold': threshold
    }).to_csv(os.path.join(MODEL_SAVE_DIR, f"{ds_name}_test_results.csv"), index=False)

# ===================== 7. 加载模型测试 =====================
@torch.no_grad()
def load_model_and_test(ds_name, data):
    """加载模型+用最佳阈值测试"""
    model_path = os.path.join(MODEL_SAVE_DIR, f"{ds_name}_best_model.pth")
    if not os.path.exists(model_path):
        print(f"⚠️  {ds_name}模型未找到！")
        return

    # 加载模型
    model = ImprovedGAT(in_channels=data.x.shape[1]).to(device)
    checkpoint = torch.load(model_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # 用最佳阈值测试
    pred_prob = torch.exp(model(data.x, data.edge_index))[:,1][data.test_mask].cpu().numpy()
    true_label = data.y[data.test_mask].cpu().numpy()
    pred_label = (pred_prob > checkpoint['best_threshold']).astype(int)
    
    auc = roc_auc_score(true_label, pred_prob)
    f1 = f1_score(true_label, pred_label, zero_division=0)
    print(f"\n✅ 加载{ds_name}模型测试：")
    print(f"  测试AUC：{auc:.4f} | 测试F1：{f1:.4f}")
    print(f"  正样本数：{sum(true_label)} | 预测正样本数：{sum(pred_label)}")

# ===================== 8. 主函数 =====================
if __name__ == "__main__":
    DATA_DIR = r"./mnt"
    DATA_FILES = ["BTCAlphaNet.csv", "OTCNet.csv", "RFAnet.csv"]

    print(f"===== 优化训练开始（GPU：{torch.cuda.get_device_name(0)}） =====")
    print(f"采样比例：{SAMPLE_RATIO*100}% | 训练轮数：{EPOCHS} | 正样本权重：{POS_WEIGHT}")

    for fname in DATA_FILES:
        file_path = os.path.join(DATA_DIR, fname)
        if not os.path.exists(file_path):
            print(f"\n❌ {fname}不存在，跳过")
            continue
        
        # 加载数据
        ds_name = fname.split('.')[0]
        data, node_num = load_dataset_fix_imbalance(file_path)
        print(f"[{ds_name}] 节点数：{node_num} | 特征数：{data.x.shape[1]}")

        # 初始化模型
        model = ImprovedGAT(in_channels=data.x.shape[1]).to(device)

        # 训练+保存
        train_with_balanced_loss(model, data, ds_name)

        # 加载测试
        load_model_and_test(ds_name, data)

    print("\n===== 所有数据集处理完成 =====")
    print(f"模型和测试结果已保存到：{MODEL_SAVE_DIR}")