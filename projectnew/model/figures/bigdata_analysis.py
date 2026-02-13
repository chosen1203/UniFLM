from pyspark.sql import SparkSession
from pyspark.sql.functions import col, desc, count

# 1. 初始化 Spark
spark = SparkSession.builder \
    .appName("Ethereum Analysis") \
    .master("local[*]") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()

# 2. 读取数据 (关键修改：header=False)
csv_file_path = r"D:/深度学习/projectnew/model/ethereum_data.csv"

try:
    print("正在读取千万级数据，请稍候...")
    
    # 修改点 A: header=False，表示不要把第一行当列名
    df = spark.read.csv(csv_file_path, header=False, inferSchema=True)
    
    # 修改点 B: 手动给这两列起名字
    # 根据你的输出，似乎只有两列数据。我们暂且命名为 "from_address" (转出) 和 "to_address" (转入)
    # 如果实际有更多列，Spark 会自动命名为 _c2, _c3，不影响运行
    if len(df.columns) >= 2:
        df = df.withColumnRenamed("_c0", "from_address") \
               .withColumnRenamed("_c1", "to_address")
    
    print("\n--- [1] 修正后的数据结构 ---")
    df.printSchema() 
    
    print("\n--- [2] 数据预览 ---")
    df.show(5, truncate=False) # truncate=False 可以显示完整的地址，不显示省略号
    
    print("\n--- [3] 数据量确认 ---")
    # count() 会触发全表扫描，1300万条可能需要几秒钟
    print(f"处理数据量: {df.count()} 条")

    # ---------------------------------------------------------
    # 4. 核心分析：寻找交易最频繁的“巨鲸”账户
    # ---------------------------------------------------------
    print("\n--- [4] 正在计算活跃账户排名 (Spark MapReduce过程)... ---")
    
    # 逻辑：按 from_address 分组 -> 计数 -> 降序排列 -> 取前20名
    top_senders = df.groupBy("from_address") \
                    .count() \
                    .orderBy(desc("count"))
    
    print("计算完成！展示交易次数最多的前 20 个账户：")
    top_senders.show(20, truncate=False)
    
    # ---------------------------------------------------------
    # 5. 进阶分析：寻找资金汇聚点 (疑似洗钱/交易所/ICO)
    # ---------------------------------------------------------
    print("\n--- [5] 正在计算资金接收大户 (Top Receivers)... ---")
    top_receivers = df.groupBy("to_address") \
                      .count() \
                      .orderBy(desc("count"))
                      
    top_receivers.show(20, truncate=False)

except Exception as e:
    print(f"出错啦: {e}")

finally:
    spark.stop()