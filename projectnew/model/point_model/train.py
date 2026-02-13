import os
import argparse
import sys
import json
import numpy as np
from prettytable import PrettyTable
from matplotlib import pyplot as plt
import torch
import torch.optim as optim
from mydataset import CocoKeypoint
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from model import resnet50
import torch.nn as nn
from tqdm import tqdm
def makesure_point(pre,target_points):
    # 确保 pre 的第一个点 P1 和 target 中的第一个点的 x 坐标相邻且靠左
    for i in range(pre.shape[0]):
        # pre 的点对
        p1 = pre[i, :2].clone()
        p2 = pre[i, 2:].clone()

        # target 的点对
        t1 = target_points[i, :2].clone()
        t2 = target_points[i, 2:].clone()

        if (p2[0] < p1[0]):
            pre[i, :2] = p2
            pre[i, 2:] = p1


        if (t2[0] < t1[0]):
            target_points[i, :2] = t2
            target_points[i, 2:] = t1

def calculate_metrics(pre, target_points):
    # Flatten the tensors
    pre = pre.view(-1).cpu().detach().numpy()
    target_points = target_points.view(-1).cpu().detach().numpy()
    
    # Calculate MAE
    mae = np.mean(np.abs(pre - target_points))
    
    # Calculate MSE
    mse = np.mean((pre - target_points) ** 2)
    
    # Calculate RMSE
    rmse = np.sqrt(mse)
    
    # Calculate R^2
    ss_total = np.sum((target_points - np.mean(target_points)) ** 2)
    ss_residual = np.sum((target_points - pre) ** 2)
    r2 = 1 - (ss_residual / ss_total)
    
    return mae, mse, rmse, r2


def main(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"using {device} device.")

    if os.path.exists("./weights") is False:
        os.makedirs("./weights")

    tb_writer = SummaryWriter()
    # 实例化训练数据集
    image_path = args.data_path
    assert os.path.exists(image_path), "{} path does not exist.".format(image_path)
    batch_size = args.batch_size
    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])  # number of workers
    print('Using {} dataloader workers every process'.format(nw))

    train_dataset = CocoKeypoint(
        root=image_path,
        dataset="train",
        gt_json_path=args.gt_json_path,
        initial_points_json=args.pre_json_path
    )
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=nw, collate_fn=CocoKeypoint.collate_fn)

    val_dataset = CocoKeypoint(
        root=image_path,
        dataset="val",
        gt_json_path=args.gt_json_path,
        initial_points_json=args.pre_json_path
    )
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=nw, collate_fn=CocoKeypoint.collate_fn)


    # Device configuration
    device = args.device
    # Create model, define loss function and optimizer
    model = resnet50(num_classes=args.num_classes).to(device)
    criterion = nn.MSELoss()
    # optimizer = optim.Adam(model.parameters(), lr=args.lr)

    train_steps = len(train_dataloader)
    val_steps = len(val_dataloader)

    pg = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(pg, lr=args.lr, weight_decay=args.wd)

    best_val_loss = float('inf')
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        train_bar = tqdm(train_dataloader, file=sys.stdout)
        train_mae, train_mse, train_rmse, train_r2 = 0.0, 0.0, 0.0, 0.0
        for step, data in enumerate(train_bar):
            images, initial_points, target_points = data
            images = images.to(device)
            initial_points = torch.tensor(initial_points).to(device).float()
            target_points = torch.tensor(target_points).to(device).float()
            
            optimizer.zero_grad()
            outputs = model(images)
            # 确保point对应一致
            iniview = initial_points.view(-1,4)
            initial_points = iniview
            tarview = target_points.view(-1,4)
            makesure_point(initial_points,tarview)
            pre = initial_points + outputs
            # 计算loss
            loss = criterion(pre, tarview)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            mae, mse, rmse, r2 = calculate_metrics(pre, tarview)
            train_mae += mae
            train_mse += mse
            train_rmse += rmse
            train_r2 += r2

        epoch_loss = running_loss / train_steps
        avg_train_mae = train_mae / train_steps
        avg_train_mse = train_mse / train_steps
        avg_train_rmse = train_rmse / train_steps
        avg_train_r2 = train_r2 / train_steps
        print(f"Epoch {epoch}/{args.epochs}, Train Loss: {epoch_loss:.4f}")

        model.eval()
        val_loss = 0.0
        val_mae, val_mse, val_rmse, val_r2 = 0.0, 0.0, 0.0, 0.0
        with torch.no_grad():
            for images, initial_points, target_points in val_dataloader:
                images = images.to(device)
                initial_points = torch.tensor(initial_points).to(device).float()
                target_points = torch.tensor(target_points).to(device).float()
                
                outputs = model(images)
                #确保point对应一致
                iniview = initial_points.view(-1, 4)
                tarview = target_points.view(-1,4)
                makesure_point(iniview,tarview)
                pre = iniview + outputs
                #计算loss
                loss = criterion(pre, tarview)
                val_loss += loss.item()
                mae, mse, rmse, r2 = calculate_metrics(pre, tarview)
                val_mae += mae
                val_mse += mse
                val_rmse += rmse
                val_r2 += r2
        
        avg_val_loss = val_loss / val_steps
        avg_val_mae = val_mae / val_steps
        avg_val_mse = val_mse / val_steps
        avg_val_rmse = val_rmse / val_steps
        avg_val_r2 = val_r2 / val_steps

        print(f"Epoch {epoch}/{args.epochs}, Train Loss: {epoch_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
        print(f"Train MAE: {avg_train_mae:.4f}, Train MSE: {avg_train_mse:.4f}, Train RMSE: {avg_train_rmse:.4f}, Train R2: {avg_train_r2:.4f}")
        print(f"Val MAE: {avg_val_mae:.4f}, Val MSE: {avg_val_mse:.4f}, Val RMSE: {avg_val_rmse:.4f}, Val R2: {avg_val_r2:.4f}")

        tb_writer.add_scalar("Train Loss", epoch_loss, epoch)
        tb_writer.add_scalar("Train MAE", avg_train_mae, epoch)
        tb_writer.add_scalar("Train MSE", avg_train_mse, epoch)
        tb_writer.add_scalar("Train RMSE", avg_train_rmse, epoch)
        tb_writer.add_scalar("Train R2", avg_train_r2, epoch)
        tb_writer.add_scalar("Val Loss", avg_val_loss, epoch)
        tb_writer.add_scalar("Val MAE", avg_val_mae, epoch)
        tb_writer.add_scalar("Val MSE", avg_val_mse, epoch)
        tb_writer.add_scalar("Val RMSE", avg_val_rmse, epoch)
        tb_writer.add_scalar("Val R2", avg_val_r2, epoch)

        # Save the best model
        if avg_val_loss < best_val_loss:
            torch.save(model.state_dict(), args.save_weight_path)
            best_val_loss = avg_val_loss

    print('Finished Training')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_classes', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--wd', type=float, default=5e-2)
    parser.add_argument('--data-path', type=str, default="/home/sunchao/chenqiuhua/final_version/FL_1/data")  #tain、val的image所在目录 default/train/images，default/val/images
    parser.add_argument('--gt_json_path', default="/home/sunchao/chenqiuhua/final_version/FL_1/model/point_model/data/train")         #tain、val的gt点所在目录 default/annotations/train_coco.json，default/annotations/val_coco.json
    parser.add_argument('--pre_json_path', default="/home/sunchao/chenqiuhua/final_version/FL_1/model/point_model/data/train/initialpoints")      #输入的初始点所在目录 default/train_keypoints.json default/val_keypoints.json
    parser.add_argument('--save_weight_path', default="/home/sunchao/chenqiuhua/final_version/FL_1/model/point_model/weights/point_model.pth")   #输出模型权重储存位置
    # 没用
    parser.add_argument('--weights', type=str, default='./convnext_tiny_1k_224_ema.pth',
                        help='initial weights path')
    parser.add_argument('--freeze-layers', type=bool, default=False)
    parser.add_argument('--device', default='cuda:1', help='device id (i.e. 0 or 0,1 or cpu)')

    opt = parser.parse_args()

    main(opt)
