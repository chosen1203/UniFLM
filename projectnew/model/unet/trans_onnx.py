import torch 
# 这一块区域为模型加载的步骤具体可以依据自己使用情况替换
from src import u2net_lite
model_weight_path = "/data/users/lizhaofan/project/final/Forearm/model/unet/multi_train/best_model_bones.pth"
model = u2net_lite(out_ch=3)
weights = torch.load(model_weight_path)
if "model" in weights:
    model.load_state_dict(weights["model"])
else:
    model.load_state_dict(weights)
model.eval()



batch_size = 1  # 批处理大小
input_shape = (3, 384, 512)  # 输入数据

x = torch.randn(batch_size, *input_shape)  # 生成张量
export_onnx_file = "/data/users/lizhaofan/project/final/Forearm/model/unet/multi_train/u2net_bones.onnx"  # 目的ONNX文件名
torch.onnx.export(model,
                  x,
                  export_onnx_file,
                  opset_version=15,
                  do_constant_folding=True,  # 是否执行常量折叠优化
                  input_names=["input"],  # 输入名
                  output_names=["output"],  # 输出名
                  dynamic_axes={"input": {0: "batch_size"},  # 批处理变量
                                "output": {0: "batch_size"}})


