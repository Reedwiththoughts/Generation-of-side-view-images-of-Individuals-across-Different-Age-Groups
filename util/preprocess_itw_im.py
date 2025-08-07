import os
import dlib
import shutil
import requests
import numpy as np
import scipy.ndimage
import torch
import torchvision.transforms as transforms
import util.deeplab as deeplab
from PIL import Image
from util.util import download_file
from pdb import set_trace as st
import csv  # 用于读取和写入CSV文件

# 这段代码定义了一些变量，主要是一些文件路径和类别名称。
# 为了在后续的代码中使用这些文件和类别。这些文件包括预训练的ResNet模型、DeepLab模型和面部特征预测器，这些都是生成不同年龄的人的正脸图片所需要的。
# 类别名称则是DeepLab模型用于分割图像的，包括背景、皮肤、鼻子、眼睛、眉毛、耳朵、嘴巴、嘴唇、头发、帽子、脖子和衣服等。
resnet_file_path = 'deeplab_model/R-101-GN-WS.pth.tar'  # ResNet模型的文件路径
deeplab_file_path = 'deeplab_model/deeplab_model.pth'  # DeepLab模型的文件路径
predictor_file_path = 'util/shape_predictor_68_face_landmarks.dat'  # 面部特征预测器的文件路径
model_fname = 'deeplab_model/deeplab_model.pth'  # 模型的文件名
deeplab_classes = ['background' ,'skin','nose','eye_g','l_eye','r_eye','l_brow','r_brow','l_ear','r_ear','mouth','u_lip','l_lip','hair','hat','ear_r','neck_l','neck','cloth']  # DeepLab模型的类别名称


# 这段代码定义了一个名为preprocessInTheWildImage的类，该类用于处理在自然环境中拍摄的人脸图像。
# 这段代码的主要目的是为了在后续的代码中处理在自然环境中拍摄的人脸图像，包括检测面部、提取面部特征标记点和加载预训练的DeepLab模型。
class preprocessInTheWildImage():
    def __init__(self, out_size=256):
        # 构造函数，初始化一些参数和模型
        self.out_size = out_size  # 输出图像的大小

        # load landmark detector models 加载面部特征检测器模型
        self.detector = dlib.get_frontal_face_detector()  # Dlib的面部检测器
        if not os.path.isfile(predictor_file_path):  # 如果面部特征预测器的文件不存在
            print('Cannot find landmarks shape predictor model.\n'\
                  'Please run download_models.py to download the model')  # 打印错误信息
            raise OSError  # 抛出异常

        self.predictor = dlib.shape_predictor(predictor_file_path)  # 加载Dlib的面部特征预测器

        # deeplab data properties DeepLab模型的数据属性
        self.deeplab_data_transform = transforms.Compose([  # 定义一个图像变换，包括将图像转换为张量，并进行标准化
          transforms.ToTensor(),
          transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        self.deeplab_input_size = 513  # DeepLab模型的输入大小

        # load deeplab model 加载DeepLab模型
        assert torch.cuda.is_available()  # 确保CUDA可用
        torch.backends.cudnn.benchmark = True  # 启用CUDNN的自动优化
        if not os.path.isfile(resnet_file_path):  # 如果ResNet模型的文件不存在
            print('Cannot find DeeplabV3 backbone Resnet model.\n' \
                  'Please run download_models.py to download the model')  # 打印错误信息
            raise OSError  # 抛出异常

        self.deeplab_model = getattr(deeplab, 'resnet101')(  # 加载DeepLab的ResNet101模型
        	                       pretrained=True,  # 使用预训练的模型
        	                       num_classes=len(deeplab_classes),  # 类别数量
        	                       num_groups=32,  # 分组数量
        	                       weight_std=True,  # 权重标准化
        	                       beta=False)  # 不使用beta版本

        self.deeplab_model.eval()  # 将模型设置为评估模式
        if not os.path.isfile(deeplab_file_path):  # 如果DeepLab模型的文件不存在
            print('Cannot find DeeplabV3 model.\n' \
                  'Please run download_models.py to download the model')  # 打印错误信息
            raise OSError  # 抛出异常

        checkpoint = torch.load(model_fname)  # 加载模型的检查点
        state_dict = {k[7:]: v for k, v in checkpoint['state_dict'].items() if 'tracked' not in k}  # 获取模型的状态字典
        self.deeplab_model.load_state_dict(state_dict)  # 加载模型的状态字典

    def dlib_shape_to_landmarks(self, shape):
        # 这个函数将Dlib的shape对象转换为面部特征标记点
        # initialize the list of (x, y)-coordinates
        landmarks = np.zeros((68, 2), dtype=np.float32)  # 初始化面部特征标记点
    	# loop over the 68 facial landmarks and convert them
    	# to a 2-tuple of (x, y)-coordinates        
        for i in range(0, 68):  # 对于每一个特征点
            landmarks[i] = (shape.part(i).x, shape.part(i).y)  # 获取特征点的坐标
        # return the list of (x, y)-coordinates
        return landmarks  # 返回面部特征标记点

    def extract_face_landmarks(self, img):
        # detect all faces in the image and
        # keep the detection with the largest bounding box        
        # 这个函数从图像中提取面部特征标记点
        dets = self.detector(img, 1)  # 检测图像中的面部
        if len(dets) == 0:  # 如果没有检测到面部
            print ('Could not detect any face in the image, please try again with a different image')  # 打印错误信息
            raise  # 抛出异常

        max_area = 0  # 初始化最大面积为0
        max_idx = -1  # 初始化最大面积的索引为-1
        for k, d in enumerate(dets):  # 对于每一个检测到的面部
            area = (d.right() - d.left()) * (d.bottom() - d.top())  # 计算面部的面积
            if area > max_area:  # 如果面积大于最大面积
                max_area = area  # 更新最大面积
                max_idx = k  # 更新最大面积的索引

        # Get the landmarks/parts for the face in box d.
        dlib_shape = self.predictor(img, dets[max_idx])  # 获取最大面积的面部的特征点
        landmarks = self.dlib_shape_to_landmarks(dlib_shape)  # 将特征点转换为面部特征标记点
        return landmarks  # 返回面部特征标记点

    # 定义了preprocessInTheWildImage类的一个方法，名为align_in_the_wild_image，该方法用于对在自然环境中拍摄的人脸图像进行对齐。
    # 主要目的是对在自然环境中拍摄的人脸图像进行对齐
    def align_in_the_wild_image(self, np_img, lm, transform_size=4096, enable_padding=True):
        # 这个函数用于对在自然环境中拍摄的人脸图像进行对齐
        # np_img: 输入的NumPy图像
        # lm: 面部特征标记点
        # transform_size: 变换后的图像大小，默认为4096
        # enable_padding: 是否启用填充，默认为True


        # 解析面部特征标记点
        # Parse landmarks.
        lm_chin          = lm[0  : 17]  # 下巴 # left-right
        lm_eyebrow_left  = lm[17 : 22]  # 左眉毛 # left-right
        lm_eyebrow_right = lm[22 : 27]  # 右眉毛 # left-right
        lm_nose          = lm[27 : 31]  # 鼻子 # top-down
        lm_nostrils      = lm[31 : 36]  # 鼻孔 # top-down
        lm_eye_left      = lm[36 : 42]  # 左眼 # left-clockwise
        lm_eye_right     = lm[42 : 48]  # 右眼 # left-clockwise
        lm_mouth_outer   = lm[48 : 60]  # 嘴巴外围 # left-clockwise
        lm_mouth_inner   = lm[60 : 68]  # 嘴巴内部 # left-clockwise


        # 处理图像，并根据图像的元数据（如年龄、性别等）将其分类到不同的文件夹中
        # 这里的作用是修改部分面部特征标记点信息，使其符合侧脸的特征点需求
        def processImlandmarks(img_filename, phase, csv_row, num):
            # 获取图像文件的基本名称（不包括目录路径）
            img_basename = os.path.basename(img_filename)
            # 获取标签文件的路径
            labels_filename = os.path.join(os.path.dirname(img_filename), 'parsings', img_basename)

            # 从CSV行中获取元数据
            age, age_conf = csv_row['age_group'], float(csv_row['age_group_confidence'])
            gender, gender_conf = csv_row['gender'], float(csv_row['gender_confidence'])
            head_pitch, head_roll, head_yaw = float(csv_row['head_pitch']), float(csv_row['head_roll']), float(csv_row['head_yaw'])
            left_eye_occluded, right_eye_occluded = float(csv_row['left_eye_occluded']), float(csv_row['right_eye_occluded'])
            glasses = csv_row['glasses']

            # 检查是否没有找到属性
            no_attributes_found = head_pitch == -1 and head_roll == -1 and head_yaw == -1 and \
                                left_eye_occluded == -1 and right_eye_occluded == -1 and glasses == -1

            # 定义条件
            age_cond = age_conf > 0.6  # 年龄置信度大于0.6
            gender_cond = gender_conf > 0.66  # 性别置信度大于0.66
            head_pose_cond = abs(head_pitch) < 30.0 and abs(head_yaw) > 80.0  # 头部姿态在一定范围内，head_pitch头部的俯仰角，head_yaw头部的左右偏转角，大于80可以近似认为是90度的侧脸
            eyes_cond = (left_eye_occluded < 90.0 and right_eye_occluded < 50.0) or (left_eye_occluded < 50.0 and right_eye_occluded < 90.0)  # 眼睛遮挡程度在一定范围内
            glasses_cond = glasses != 'Dark'  # 不戴深色眼镜

            # 定义有效性条件
            valid1 = age_cond and gender_cond and no_attributes_found
            valid2 = age_cond and gender_cond and head_pose_cond and eyes_cond and glasses_cond

            # 根据性别定义目标性别
            if gender == 'male':
                dst_gender = 'males'
            else:
                dst_gender = 'females'

            # 定义目标集群
            dst_cluster = phase + age

            # 如果满足有效性条件，将图像和标签文件复制到目标路径
            if (valid1 or valid2):
                dst_path = os.path.join(dst_gender, dst_cluster, img_basename)
                parsing_dst_path = os.path.join(dst_gender, dst_cluster, 'parsings', img_basename)
                shutil.copy(img_filename, dst_path)
                shutil.copy(labels_filename, parsing_dst_path)
            
            # 只会有左眼、左眉毛或者右眼、右眉毛
            # 解析面部特征标记点的眼睛眉毛部分
            if head_yaw > 80.0:
                lm_eyebrow_left  = lm[17 : 22]  # 左眉毛 # left-right
                lm_eye_left      = lm[36 : 42]  # 左眼 # left-clockwise
                lm_eyebrow_right = None  # 右眉毛 # left-right不需要右侧
                lm_eye_right     = None  # 右眼 # left-clockwise不需要右侧
                eye_avg      = eye_left  # 两眼的平均位置

            else:
                lm_eyebrow_right = lm[22 : 27]  # 右眉毛 # left-right
                lm_eye_right     = lm[42 : 48]  # 右眼 # left-clockwise
                lm_eyebrow_left  = None  # 左眉毛 # left-right不需要左侧
                lm_eye_left      = None  # 左眼 # left-clockwise不需要左侧
                eye_avg      = eye_right # 两眼的平均位置

        # processImlandmarks(img_filename, phase, csv_row, num) # 也不知道到底行不行，相关内容注释掉了先
        
        # Calculate auxiliary vectors. 计算辅助向量
        eye_left     = np.mean(lm_eye_left, axis=0)  # 左眼的中心点
        eye_right    = np.mean(lm_eye_right, axis=0)  # 右眼的中心点
        eye_avg      = (eye_left + eye_right) * 0.5  # 两眼的平均位置
        eye_to_eye   = eye_right - eye_left  # 从左眼到右眼的向量
        mouth_left   = lm_mouth_outer[0]  # 嘴巴左边的点
        mouth_right  = lm_mouth_outer[6]  # 嘴巴右边的点
        mouth_avg    = (mouth_left + mouth_right) * 0.5  # 嘴巴的平均位置
        eye_to_mouth = mouth_avg - eye_avg  # 从眼睛到嘴巴的向量

        # Choose oriented crop rectangle. 选择定向的裁剪矩形
        x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]  # 计算x向量
        x /= np.hypot(*x)  # 对x向量进行归一化
        x *= max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 2.2)  # 调整x向量的长度
        y = np.flipud(x) * [-1, 1]  # 计算y向量，与x向量垂直
        c = eye_avg + eye_to_mouth * 0.1  # 计算裁剪矩形的中心点
        quad = np.stack([c - x - y, c - x + y, c + x + y, c + x - y])  # 计算裁剪矩形的四个顶点
        qsize = np.hypot(*x) * 2  # 计算裁剪矩形的大小

        # Load in-the-wild image. 加载在自然环境中拍摄的图像
        img = Image.fromarray(np_img)

        # Shrink. 缩小图像
        shrink = int(np.floor(qsize / self.out_size * 0.5))  # 计算缩小的比例
        if shrink > 1:  # 如果需要缩小
            rsize = (int(np.rint(float(img.size[0]) / shrink)), int(np.rint(float(img.size[1]) / shrink)))  # 计算缩小后的大小
            img = img.resize(rsize, Image.ANTIALIAS)  # 缩小图像
            quad /= shrink  # 调整裁剪矩形的大小
            qsize /= shrink  # 调整裁剪矩形的大小

        # Crop. 裁剪图像
        border = max(int(np.rint(qsize * 0.1)), 3)  # 计算边界的大小
        crop = (int(np.floor(min(quad[:,0]))), int(np.floor(min(quad[:,1]))), int(np.ceil(max(quad[:,0]))), int(np.ceil(max(quad[:,1]))))  # 计算裁剪的范围
        crop = (max(crop[0] - border, 0), max(crop[1] - border, 0), min(crop[2] + border, img.size[0]), min(crop[3] + border, img.size[1]))  # 调整裁剪的范围
        if crop[2] - crop[0] < img.size[0] or crop[3] - crop[1] < img.size[1]:  # 如果需要裁剪
            img = img.crop(crop)  # 裁剪图像
            quad -= crop[0:2]  # 调整裁剪矩形的位置

        # Pad. 填充图像
        pad = (int(np.floor(min(quad[:,0]))), int(np.floor(min(quad[:,1]))), int(np.ceil(max(quad[:,0]))), int(np.ceil(max(quad[:,1]))))  # 计算填充的大小
        pad = (max(-pad[0] + border, 0), max(-pad[1] + border, 0), max(pad[2] - img.size[0] + border, 0), max(pad[3] - img.size[1] + border, 0))  # 调整填充的大小
        if enable_padding and max(pad) > border - 4:  # 如果需要填充
            pad = np.maximum(pad, int(np.rint(qsize * 0.3)))  # 调整填充的大小
            img = np.pad(np.float32(img), ((pad[1], pad[3]), (pad[0], pad[2]), (0, 0)), 'reflect')  # 填充图像
            h, w, _ = img.shape  # 获取图像的大小
            y, x, _ = np.ogrid[:h, :w, :1]  # 生成网格坐标
            mask = np.maximum(1.0 - np.minimum(np.float32(x) / pad[0], np.float32(w-1-x) / pad[2]), 1.0 - np.minimum(np.float32(y) / pad[1], np.float32(h-1-y) / pad[3]))  # 计算掩码
            blur = qsize * 0.02  # 计算模糊的程度
            img += (scipy.ndimage.gaussian_filter(img, [blur, blur, 0]) - img) * np.clip(mask * 3.0 + 1.0, 0.0, 1.0)  # 对图像进行模糊处理
            img += (np.median(img, axis=(0,1)) - img) * np.clip(mask, 0.0, 1.0)  # 对图像进行中值滤波
            img = Image.fromarray(np.uint8(np.clip(np.rint(img), 0, 255)), 'RGB')  # 将图像转换为PIL图像
            quad += pad[:2]  # 调整裁剪矩形的位置

        # Transform. 变换图像
        img = img.transform((transform_size, transform_size), Image.QUAD, (quad + 0.5).flatten(), Image.BILINEAR)  # 对图像进行仿射变换
        if self.out_size < transform_size:  # 如果输出大小小于变换大小
            img = img.resize((self.out_size, self.out_size), Image.ANTIALIAS)  # 缩小图像

        return img  # 返回处理后的图像


    # 定义了preprocessInTheWildImage类的两个方法，get_segmentation_maps和forward
    # 主要目的是对在自然环境中拍摄的人脸图像进行处理，包括提取面部特征标记点、对图像进行对齐和获取图像的分割图。
    def get_segmentation_maps(self, img):
        # 这个函数用于获取图像的分割图
        # img: 输入的图像

        img = img.resize((self.deeplab_input_size,self.deeplab_input_size),Image.BILINEAR)  # 将图像缩放到DeepLab模型的输入大小
        img = self.deeplab_data_transform(img)  # 对图像进行预处理
        img = img.cuda()  # 将图像移动到GPU
        self.deeplab_model.cuda()  # 将模型移动到GPU
        outputs = self.deeplab_model(img.unsqueeze(0))  # 使用模型对图像进行推理
        self.deeplab_model.cpu()  # 将模型移动回CPU
        _, pred = torch.max(outputs, 1)  # 获取预测的类别
        pred = pred.data.cpu().numpy().squeeze().astype(np.uint8)  # 将预测的类别转换为NumPy数组
        seg_map = Image.fromarray(pred)  # 将NumPy数组转换为图像
        seg_map = np.uint8(seg_map.resize((self.out_size,self.out_size), Image.NEAREST))  # 将分割图缩放到输出大小
        return seg_map  # 返回分割图

    def forward(self, img):
        # 这个函数用于处理图像
        # img: 输入的图像

        landmarks = self.extract_face_landmarks(img)  # 提取图像中的面部特征标记点
        aligned_img = self.align_in_the_wild_image(img, landmarks)  # 对图像进行对齐
        seg_map = self.get_segmentation_maps(aligned_img)  # 获取对齐后的图像的分割图
        aligned_img = np.array(aligned_img.getdata(), dtype=np.uint8).reshape(self.out_size, self.out_size, 3)  # 将对齐后的图像转换为NumPy数组
        return aligned_img, seg_map  # 返回对齐后的图像和分割图
