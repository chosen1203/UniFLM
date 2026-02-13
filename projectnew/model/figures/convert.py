import pandas as pd

# ！！！在这里修改为你刚才复制的路径！！！
# 注意：前面一定要加一个小写字母 r，引号里面是你的完整路径
file_path = r"F:/大数据实验/Ethereum Phishing Transaction Network/MulDiGraph.pkl" 

print(f"正在从路径读取：{file_path}")

try:
    data = pd.read_pickle(file_path)
    print("读取成功！")
    
    # 接下来转换逻辑...
    if isinstance(data, pd.DataFrame):
        print("检测到表格数据，正在保存为 CSV...")
        data.to_csv("ethereum_data.csv", index=False)
    else:
        # 如果是图结构，可能需要NetworkX处理，或者先转成简单列表
        print(f"数据类型是：{type(data)}，尝试强制转换...")
        # 这里可能需要根据具体结构调整
        import networkx as nx
        if isinstance(data, nx.Graph) or isinstance(data, nx.DiGraph):
             # 如果是图对象，导出边列表
             print("检测到是 NetworkX 图对象，正在导出边列表...")
             nx.write_edgelist(data, "ethereum_data.csv", delimiter=',', data=['value', 'timestamp'])
        else:
             pd.DataFrame(data).to_csv("ethereum_data.csv", index=False)
             
    print("转换完成，文件保存在当前脚本目录。")

except FileNotFoundError:
    print("还是找不到文件，请检查路径是否正确！")
except Exception as e:
    print(f"发生了其他错误: {e}")