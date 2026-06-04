"""
模型加载器 - 从原始项目代码导入模型定义并加载已训练权重
"""
import sys
import os
import torch


def _strip_module_prefix(state_dict):
    """去除 DataParallel 的 'module.' 前缀"""
    new_state_dict = {}
    for k, v in state_dict.items():
        name = k[7:] if k.startswith("module.") else k
        new_state_dict[name] = v
    return new_state_dict


def load_unet_model(weights_path, num_classes, device):
    """
    加载 U2-Net Full (含 DCA + BottleGATE) 模型

    从 d:\\研一论文\\model\\unet\\ 中的 src.model_empty 导入 u2net_full

    Args:
        weights_path: best_model_FL.pth 路径
        num_classes: 输出类别数 (背景+骨骼=2)
        device: torch device

    Returns:
        model: 加载了权重的 U2Net 模型 (eval mode)
    """
    # ---- 将原始项目路径加入 sys.path 以便导入 ----
    unet_src = r"d:\研一论文\model\unet"
    if unet_src not in sys.path:
        sys.path.insert(0, unet_src)

    try:
        from src.model_empty import u2net_full
    except ImportError as e:
        raise ImportError(
            f"无法导入 U2Net 模型。请确认路径正确: {unet_src}\n"
            f"原始错误: {e}\n"
            f"请确保已安装所有依赖: pip install einops"
        )

    print(f"[model_loader] 正在从 {weights_path} 加载 U2-Net 权重...")

    model = u2net_full(out_ch=num_classes)

    checkpoint = torch.load(weights_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
    else:
        state_dict = checkpoint

    state_dict = _strip_module_prefix(state_dict)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    print(f"[model_loader] U2-Net 加载完成 (out_ch={num_classes})")
    return model


def load_point_model(weights_path, num_classes, device):
    """
    加载 ResNet50 关键点回归模型

    从 d:\\研一论文\\model\\point_model\\ 中的 model 导入 resnet50

    Args:
        weights_path: point_model.pth 路径
        num_classes: 输出回归值数量 (4)
        device: torch device

    Returns:
        model: 加载了权重的 ResNet50 模型 (eval mode)
    """
    point_src = r"d:\研一论文\model\point_model"
    if point_src not in sys.path:
        sys.path.insert(0, point_src)

    try:
        from model import resnet50
    except ImportError as e:
        raise ImportError(
            f"无法导入 ResNet50 模型。请确认路径正确: {point_src}\n"
            f"原始错误: {e}"
        )

    print(f"[model_loader] 正在从 {weights_path} 加载 Point Model 权重...")

    model = resnet50(num_classes=num_classes, include_top=True)

    checkpoint = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(checkpoint, strict=True)
    model.to(device)
    model.eval()

    print(f"[model_loader] Point Model 加载完成 (num_classes={num_classes})")
    return model


# ---- 测试 ----
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")

    # 测试加载 U2-Net
    unet = load_unet_model(
        r"d:\研一论文\model\unet\multi_train\best_model_FL.pth",
        num_classes=2,
        device=device
    )
    print(f"U2-Net 参数数量: {sum(p.numel() for p in unet.parameters()) / 1e6:.2f}M")

    # 测试加载 Point Model
    point_model = load_point_model(
        r"d:\研一论文\model\point_model\weights\point_model.pth",
        num_classes=4,
        device=device
    )
    print(f"Point Model 参数数量: {sum(p.numel() for p in point_model.parameters()) / 1e6:.2f}M")

    print("模型加载测试通过！")
