import pandas as pd
import networkx as nx
import pickle

# 修改为你的文件路径
pkl_path = r"F:/大数据实验/Ethereum Phishing Transaction Network/MulDiGraph.pkl"  
csv_output_path = r"F:/大数据实验/Ethereum Phishing Transaction Network/transactions_full.csv"

print(f">>> 正在读取图文件: {pkl_path} ...")

try:
    # 1. 读取 Pickle 文件
    # 注意：这里读出来的是一个图对象 (G)，不是 DataFrame
    with open(pkl_path, 'rb') as f:
        G = pickle.load(f)

    print(f"✅ 图对象加载成功！类型: {type(G)}")
    print(f"📊 图统计: 节点数={G.number_of_nodes()}, 边数={G.number_of_edges()}")

    # 2. 提取边数据 (关键步骤)
    # 我们遍历图中的每一条边，把 (起点, 终点, 属性字典) 拿出来
    print(">>> 正在提取交易记录 (这可能需要一点时间)...")
    
    edge_data = []
    # G.edges(data=True) 会返回: src, dst, {attributes}
    for src, dst, data in G.edges(data=True):
        # 把起点和终点放入字典
        row = {
            'src': src,
            'dst': dst
        }
        # 把边的属性（金额、时间等）也合并进去
        row.update(data)
        edge_data.append(row)

    # 3. 转为 DataFrame
    df = pd.DataFrame(edge_data)

    print(">>> 原始列名预览:", df.columns.tolist())
    print(df.head())

    # 4. 重命名列 (为了适配 Spark 代码)
    # NetworkX 里的属性名可能叫 'amount', 'value', 'weight' 等
    # 我们统一改成标准格式：src, dst, value, timestamp
    
    # 自动检测金额列名
    rename_map = {}
    if 'amount' in df.columns:
        rename_map['amount'] = 'value'
    elif 'weight' in df.columns:
        rename_map['weight'] = 'value'
        
    # 自动检测时间列名
    if 'time' in df.columns:
        rename_map['time'] = 'timestamp'
        
    # 执行重命名
    if rename_map:
        df = df.rename(columns=rename_map)
        print(f"✅ 已重命名列: {rename_map}")

    # 5. 保存 CSV
    print(f">>> 正在保存为 CSV: {csv_output_path}")
    df.to_csv(csv_output_path, index=False)
    print("🎉 转换完成！现在可以用 Spark 读取了。")

except Exception as e:
    print(f"❌ 发生错误: {e}")