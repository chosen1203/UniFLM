import cv2
import os
import numpy as np
import matplotlib.pyplot as plt
import math
import json
import pandas as pd
inputpath = "../predictions"
outpathdis = "dis_ValidB_HL.xlsx"
outpathlen = "metric_ValidB_HL.xlsx"
outpathjs = "train_keypoints_VBH.json"
def euclidean_distance(p1, p2):
    return np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)
def edl(a):
    
    # 计算每对相邻顶点之间的距离
    length1 = euclidean_distance(a[0], a[1])
    length2 = euclidean_distance(a[1], a[2])
    length3 = euclidean_distance(a[2], a[3])
    length4 = euclidean_distance(a[3], a[0])
    # print(length1,length2,length3,length4)

    # 最长边为矩形的长度
    rect_length = max(length1, length2,length3,length4)
    rect_width = min(length1, length2,length3,length4)
    return rect_length



def calmetricall():
    # 1 图像读取
    file_path = inputpath
    filenames = os.listdir(file_path)  #读取文件
    # 创建一个空的列表来存储结果
    results = []
    for f in filenames:
        fp = os.path.join(file_path, f)
        img = cv2.imread(fp)
        img2 =img.copy()
        imgray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

        # 2 转换为二值图
        ret,thresh = cv2.threshold(imgray,127,255,0)

        # 3 轮廓提取
        contours, hierarchy = cv2.findContours(thresh,1,2)

        # 4 将轮廓绘制在图像上
        temp = np.zeros(img.shape, np.uint8)  # 生成黑背景
        img1 = cv2.drawContours(temp, contours, -1, (0,0,255), 2)
        cnt=contours[0]
        s = cv2.minAreaRect(cnt)
        a = cv2.boxPoints(s)
        a = np.int0(a)#必须转换a的类型为int型

        cv2.polylines(img2,[a],True,(0,0,255),3)
        print(f'{f}矩形拟合长度是:',edl(a),'\n')
        # 将结果添加到列表
        results.append({
            'Filename': f,
            'Length': edl(a),
        })
    # 将结果转换为DataFrame
    df = pd.DataFrame(results)

    # 将DataFrame写入Excel文件
    df.to_excel(outpathlen, index=False)
    
def caldisall():
    # 1 图像读取
    file_path = inputpath
    filenames = os.listdir(file_path)  #读取文件
    # 创建一个空的列表来存储结果
    results = []
    for f in filenames:
        fp = os.path.join(file_path, f)
        img = cv2.imread(fp)
        img2 =img.copy()
        imgray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

        # 2 转换为二值图
        ret,thresh = cv2.threshold(imgray,127,255,0)

        # 3 轮廓提取
        contours, hierarchy = cv2.findContours(thresh,1,2)

        # 4 将轮廓绘制在图像上
        temp = np.zeros(img.shape, np.uint8)  # 生成黑背景
        img1 = cv2.drawContours(temp, contours, -1, (0,0,255), 2)
        cnt=contours[0]
        # 5.画点

        # 确保找到至少一个轮廓
        if len(contours) > 0:
            cnt = contours[0]

            # 计算最远的两个点之间的距离
            max_distance = 0
            point1 = None
            point2 = None

            for i in range(len(cnt)):
                for j in range(i + 1, len(cnt)):
                    p1 = cnt[i][0]
                    p2 = cnt[j][0]
                    distance = math.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)
                    if distance > max_distance:
                        max_distance = distance
                        point1 = p1
                        point2 = p2
        
        # 将结果添加到列表
        
            results.append({
                'Filename': f,
                'Max Distance': max_distance,
                'Point 1': point1,
                'Point 2': point2
            })

            print(f'{f} 最远点距离是: {max_distance}\n')
    # 将结果转换为DataFrame
    df = pd.DataFrame(results)

    # 将DataFrame写入Excel文件
    df.to_excel(outpathdis, index=False)

def calmetone():
    # 1 图像读取
    img = cv2.imread('./100.png')
    img2 =img.copy()
    imgray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

    # 2 转换为二值图
    ret,thresh = cv2.threshold(imgray,127,255,0)

    # 3 轮廓提取
    contours, hierarchy = cv2.findContours(thresh,1,2)

    # 4 将轮廓绘制在图像上
    temp = np.zeros(img.shape, np.uint8)  # 生成黑背景
    img1 = cv2.drawContours(temp, contours, -1, (0,0,255), 2)
    cnt=contours[0]

    # 5 椭圆拟合
    # ellipse = cv2.fitEllipse(cnt)
    # img2 = cv2.ellipse(img2,ellipse,(0,255,0),2)

    # 6 直线拟合
    # rows,cols = img.shape[:2]
    # [vx,vy,x,y] = cv2.fitLine(cnt, cv2.DIST_L2,0,0.01,0.01)
    # lefty = int((-x*vy/vx) + y)
    # righty = int(((cols-x)*vy/vx)+y)
    # img2 = cv2.line(img2,(cols-1,righty),(0,lefty),(255,0,0),2)
        
    s = cv2.minAreaRect(cnt)
    a = cv2.boxPoints(s)
    a = np.int0(a)#必须转换a的类型为int型

    cv2.polylines(img2,[a],True,(0,0,255),3)
    print('矩形拟合的长度是',edl(a))

    # 7 图像显示
    names = ['原图','轮廓检测结果','椭圆、直线拟合']
    images =  [img,img1,img2]
               
    plt.figure(figsize=(25,16))
    plt.subplot(1,2,1)
    plt.imshow(images[0])
    plt.subplot(1,2,2)
    plt.imshow(images[2])
    plt.show()
    return img2
    

def caldisone():
    # 1 图像读取
    img = cv2.imread('./080.png')
    img2 =img.copy()
    imgray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

    # 2 转换为二值图
    ret,thresh = cv2.threshold(imgray,127,255,0)

    # 3 轮廓提取
    contours, hierarchy = cv2.findContours(thresh,1,2)

    # 4 将轮廓绘制在图像上
    temp = np.zeros(img.shape, np.uint8)  # 生成黑背景
    img1 = cv2.drawContours(temp, contours, -1, (0,0,255), 2)
    cnt=contours[0]

    # 5.画点
    # 确保找到至少一个轮廓
    if len(contours) > 0:
        cnt = contours[0]

        # 计算最远的两个点之间的距离
        max_distance = 0
        point1 = None
        point2 = None

        for i in range(len(cnt)):
            for j in range(i + 1, len(cnt)):
                p1 = cnt[i][0]
                p2 = cnt[j][0]
                distance = math.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)
                if distance > max_distance:
                    max_distance = distance
                    point1 = p1
                    point2 = p2

        print("最远的两个点之间的距离为:", max_distance)
        print("点1:", point1)
        print("点2:", point2)

        # 可选：将最远的两个点绘制到图像上
        if point1 is not None and point2 is not None:
            img2 = img.copy()
            cv2.circle(img2, tuple(point1), 5, (0, 255, 0), -1)
            cv2.circle(img2, tuple(point2), 5, (0, 255, 0), -1)
            cv2.line(img2, tuple(point1), tuple(point2), (255, 0, 0), 2)
    # 7 图像显示
    names = ['原图','轮廓检测结果','椭圆、直线拟合']
    images =  [img,img1,img2]

    plt.figure(figsize=(25,16))
    plt.subplot(1,2,1)
    plt.imshow(images[0])
    plt.subplot(1,2,2)
    plt.imshow(images[2])
    plt.show()
    return img2

def caldisall_json():
    # 1 图像读取
    file_path = inputpath
    filenames = os.listdir(file_path)  #读取文件
    # 创建一个空的列表来存储结果
    results = []
    for f in filenames:
        fp = os.path.join(file_path, f)
        img = cv2.imread(fp)
        img2 =img.copy()
        imgray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

        # 2 转换为二值图
        ret,thresh = cv2.threshold(imgray,127,255,0)

        # 3 轮廓提取
        contours, hierarchy = cv2.findContours(thresh,1,2)

        # 4 将轮廓绘制在图像上
        temp = np.zeros(img.shape, np.uint8)  # 生成黑背景
        img1 = cv2.drawContours(temp, contours, -1, (0,0,255), 2)
        cnt=contours[0]
        # 5.画点

        # 确保找到至少一个轮廓
        if len(contours) > 0:
            cnt = contours[0]

            # 计算最远的两个点之间的距离
            max_distance = 0
            point1 = None
            point2 = None

            for i in range(len(cnt)):
                for j in range(i + 1, len(cnt)):
                    p1 = cnt[i][0]
                    p2 = cnt[j][0]
                    distance = math.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)
                    if distance > max_distance:
                        max_distance = distance
                        point1 = p1
                        point2 = p2
        
        # 确保 y1 比 y2 小
            if point1[1] > point2[1]:
                point1, point2 = point2, point1
        

        # 将结果添加到列表
        
            results.append({
                "filename": f,
                "keypoints": [float(point1[0]), float(point1[1]), float(point2[0]), float(point2[1])]
            })

            print(f'{f} 最远点距离是: {max_distance}\n')

    # 将结果写入 JSON 文件
    with open(outpathjs, 'w', encoding='utf-8') as outfile:
        json.dump(results, outfile, ensure_ascii=False, indent=4)

# caldisall()
# calmetricall()
# caldisall_json()
# img = caldisone()[point1[0], point1[1], point2[0], point2[1]]
# img2 = calmetone()
# plt.figure(figsize=(25,16))
# plt.subplot(1,2,1)
# plt.imshow(img)
# plt.subplot(1,2,2)
# plt.imshow(img2)
# plt.show()
# caldisall()
# calmetricall()
