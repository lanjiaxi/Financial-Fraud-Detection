# 补充所有必要的import（解决NameError）
import os
import torch
import torch.nn as nn  # 关键：添加nn的导入
import torch.nn.functional as F
import pandas as pd
import numpy as np
from torch_geometric.data import Data
from torch_geometric.nn import GATConv
from sklearn.preprocessing import StandardScaler  # 补充scaler导入

# 配置
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
MODEL_DIR = "./trained_models"
DATA_DIR = r"./mnt"

# 模型定义（和训练时一致）
class ImprovedGAT(nn.Module):
    def __init__(self, in_channels=7, hidden_channels=32, out_channels=2, num_heads=4):
        super().__init__()
        self.gat1 = GATConv(in_channels, hidden_channels, heads=num_heads, concat=True).to(DEVICE)
        self.gat2 = GATConv(hidden_channels*num_heads, hidden_channels, heads=num_heads, concat=False).to(DEVICE)
        self.fc = nn.Linear(hidden_channels, out_channels).to(DEVICE)
        self.dropout = nn.Dropout(0.3).to(DEVICE)

    def forward(self, x, edge_index):
        x = self.gat1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.gat2(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        return F.log_softmax(self.fc(x), dim=1)

# 加载模型+预测函数
def load_model_predict(ds_name, new_data_path=None):
    """
    加载训练好的模型，预测新数据
    :param ds_name: 数据集名称（如BTCAlphaNet）
    :param new_data_path: 新数据路径（None则用测试集）
    """
    # 1. 加载模型和最佳阈值
    model_path = os.path.join(MODEL_DIR, f"{ds_name}_best_model.pth")
    if not os.path.exists(model_path):
        print(f"❌ 未找到{ds_name}模型：{model_path}")
        return None
    
    checkpoint = torch.load(model_path, map_location=DEVICE)
    best_threshold = checkpoint['best_threshold']
    
    # 2. 初始化模型
    model = ImprovedGAT(in_channels=7).to(DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"✅ 加载{ds_name}模型完成，最佳阈值：{best_threshold:.3f}")

    # 3. 加载测试数据（或新数据）
    if new_data_path is None:
        test_result_path = os.path.join(MODEL_DIR, f"{ds_name}_test_results.csv")
        if not os.path.exists(test_result_path):
            print(f"❌ 未找到{ds_name}测试结果：{test_result_path}")
            return None
        
        test_df = pd.read_csv(test_result_path)
        print(f"\n📊 {ds_name}测试集结果：")
        print(f"  总样本数：{len(test_df)}")
        print(f"  真实诈骗数：{test_df['true_label'].sum()}")
        print(f"  预测诈骗数：{test_df['pred_label'].sum()}")
        print(f"  准确率：{((test_df['true_label'] == test_df['pred_label']).sum() / len(test_df)):.4f}")
        return test_df

    # 4. 预测新数据（示例）
    else:
        if not os.path.exists(new_data_path):
            print(f"❌ 新数据文件不存在：{new_data_path}")
            return None
        
        # 新数据预处理（和训练时一致）
        df = pd.read_csv(new_data_path, sep=',', header=None, names=['source', 'target', 'rating', 'time'])
        all_nodes = set(df['source']) | set(df['target'])
        node2idx = {n:i for i,n in enumerate(all_nodes)}
        df['source'] = df['source'].map(node2idx)
        df['target'] = df['target'].map(node2idx)
        df = df.dropna(subset=['source', 'target'])  # 处理NaN
        
        # 提取特征（7维）
        node_feat = []
        for i in range(len(all_nodes)):
            node_edges = df[(df['source']==i) | (df['target']==i)]
            if len(node_edges) == 0:
                feat = [0,0,0,0,0,0,0]
            else:
                feat = [
                    node_edges['rating'].mean(),
                    node_edges['rating'].std() if len(node_edges)>1 else 0,
                    len(node_edges),
                    node_edges['source'].nunique(),
                    node_edges['target'].nunique(),
                    (node_edges['rating']>0).sum() / len(node_edges),
                    (node_edges['time'].max() - node_edges['time'].min()) if len(node_edges)>1 else 0
                ]
            node_feat.append(feat)
        
        # 标准化
        scaler = StandardScaler()
        node_feat = scaler.fit_transform(node_feat)
        x = torch.tensor(node_feat, dtype=torch.float32).to(DEVICE)
        edge_index_np = np.array([df['source'].values, df['target'].values], dtype=np.int64)
        edge_index = torch.tensor(edge_index_np, dtype=torch.long).to(DEVICE)

        # 预测
        with torch.no_grad():
            out = model(x, edge_index)
            pred_prob = torch.exp(out)[:,1].cpu().numpy()
            pred_label = (pred_prob > best_threshold).astype(int)
        
        # 保存预测结果
        pred_df = pd.DataFrame({
            'node_id': list(all_nodes),
            'pred_prob': pred_prob,
            'pred_label': pred_label
        })
        pred_df.to_csv(f"{ds_name}_new_data_pred.csv", index=False)
        print(f"\n📈 新数据预测完成，结果保存到：{ds_name}_new_data_pred.csv")
        return pred_df

# 运行示例
if __name__ == "__main__":
    # 1. 预测BTCAlphaNet测试集（核心示例）
    print("===== 测试集预测 =====")
    btc_result = load_model_predict("BTCAlphaNet")
    
    # 2. 预测新数据（取消注释并替换路径）
    # print("\n===== 新数据预测 =====")
    # load_model_predict("BTCAlphaNet", new_data_path=f"{DATA_DIR}/new_data.csv")