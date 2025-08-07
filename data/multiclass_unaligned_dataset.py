### Copyright (C) 2020 Roy Or-El. All rights reserved.
### Licensed under the CC BY-NC-SA 4.0 license (https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode).
# 导入必要的库
import os.path
import re
import torch
import random
import numpy as np
from data.base_dataset import BaseDataset
from data.dataset_utils import list_folder_images, get_transform
from util.preprocess_itw_im import preprocessInTheWildImage
from PIL import Image
from pdb import set_trace as st

# 定义年龄分组的上界
CLASSES_UPPER_BOUNDS = [2, 6, 9, 14, 19, 29, 39, 49, 69, 120]

#定义名为MulticlassUnalignedDataset的数据集类，它继承了BaseDataset类，主要用于初始化和处理多类非对齐数据集，以便于在训练模型时使用
# 定义多类非对齐数据集类
class MulticlassUnalignedDataset(BaseDataset):
    # 初始化函数
    def initialize(self, opt):
        self.opt = opt  # 保存选项
        self.root = opt.dataroot  # 数据根目录
        self.name_mapping = {}  # 名称映射
        self.prev_A = -1  # 上一个A类
        self.prev_B = -1  # 上一个B类
        self.class_A = -1  # A类
        self.class_B = -1  # B类
        self.get_samples = False  # 是否获取样本
        if not self.opt.isTrain:  # 如果不是训练阶段
            self.in_the_wild = opt.in_the_wild  # 是否在wild
        else:
            self.in_the_wild = False  # 否则不在wild

        # find all existing classes in root 在根目录中找到所有存在的类
        if not self.in_the_wild:
            self.tempClassNames = []  # 临时类名列表
            subDirs = next(os.walk(self.root))[1]  # 获取所有子目录
            for currDir in subDirs:
                if self.opt.isTrain:  # 如果是训练阶段
                    prefix = 'train'  # 前缀为'train'
                else:
                    prefix = 'test'  # 否则前缀为'test'
                if prefix in currDir:  # 如果类名以前缀开始
                    len_prefix = len(prefix)
                    className = currDir[len_prefix:]  # 获取类名
                    self.tempClassNames += [className]  # 添加到临时类名列表

            # sort classes 排序类
            if len(self.opt.sort_order) > 0:
                self.classNames = []  # 类名列表
                for i, nextClass in enumerate(self.opt.sort_order):
                    for currClass in self.tempClassNames:
                        if nextClass == currClass:
                            self.classNames += [currClass]  # 添加到类名列表
                            curr_class_num = self.assign_age_class(currClass)  # 分配年龄类
                            self.name_mapping[currClass] = curr_class_num  # 添加到名称映射
            else:
                self.classNames = sorted(self.tempClassNames)  # 排序临时类名列表
                for i, currClass in enumerate(self.classNames):
                    curr_class_num = self.assign_age_class(currClass)  # 分配年龄类
                    self.name_mapping[currClass] = curr_class_num  # 添加到名称映射
        else:
            self.classNames = []  # 类名列表
            for i, nextClass in enumerate(self.opt.sort_order):
                self.classNames += [nextClass]  # 添加到类名列表
                curr_class_num = self.assign_age_class(nextClass)  # 分配年龄类
                self.name_mapping[nextClass] = curr_class_num  # 添加到名称映射

        self.active_classes_mapping = {}  # 活动类映射

        for i, name in enumerate(self.classNames):
            self.active_classes_mapping[i] = self.name_mapping[name]  # 添加到活动类映射

        self.numClasses = len(self.classNames)  # 类的数量
        opt.numClasses = self.numClasses  # 选项的类的数量
        opt.classNames = self.classNames  # 选项的类名

        # set class counter for test mode 设置测试模式的类计数器
        if self.opt.isTrain is False:
            opt.batchSize = self.numClasses  # 批量大小为类的数量
            self.class_counter = 0  # 类计数器
            self.img_counter = 0  # 图像计数器

        # arrange directories 安排目录
        if not self.in_the_wild:
            self.dirs = []  # 目录列表
            self.img_paths = []  # 图像路径列表
            self.parsing_paths = []  # 解析路径列表
            self.sizes = []  # 大小列表

            for currClass in self.classNames:
                self.dirs += [os.path.join(self.root, opt.phase + currClass)]  # 添加到目录列表
                imgs, parsings = list_folder_images(self.dirs[-1], self.opt)  # 列出文件夹中的图像
                self.img_paths += [imgs]  # 添加到图像路径列表
                self.parsing_paths += [parsings]  # 添加到解析路径列表
                self.sizes += [len(self.img_paths[-1])]  # 添加到大小列表

        opt.dataset_size = self.__len__()  # 数据集大小

        self.transform = get_transform(opt)  # 获取转换

        if (not self.opt.isTrain) and self.in_the_wild:
            self.preprocessor = preprocessInTheWildImage(out_size=opt.fineSize)  # 预处理wild图像


    # MulticlassUnalignedDataset类的一部分，主要用于设置样本模式、分配年龄类别、对图像进行遮罩处理以及从路径获取项目。
    # 设置样本模式的函数
    def set_sample_mode(self, mode=False):
        self.get_samples = mode  # 设置是否获取样本
        self.class_counter = 0  # 类计数器重置为0
        self.img_counter = 0  # 图像计数器重置为0

    # 分配年龄类别的函数
    def assign_age_class(self, class_name):
        ages = [int(s) for s in re.split('-|_', class_name) if s.isdigit()]  # 从类名中提取年龄
        max_age = ages[-1]  # 获取最大年龄
        for i in range(len(CLASSES_UPPER_BOUNDS)):  # 遍历年龄分组的上界
            if max_age <= CLASSES_UPPER_BOUNDS[i]:  # 如果最大年龄小于等于当前上界
                break  # 跳出循环

        return i  # 返回年龄类别

    # 对图像进行遮罩处理的函数
    def mask_image(self, img, parsings):
        labels_to_mask = [0,14,15,16,18]  # 需要遮罩的标签
        for idx in labels_to_mask:  # 遍历需要遮罩的标签
            img[parsings == idx] = 128  # 将对应标签的图像像素值设置为128

        return img  # 返回处理后的图像

    # 从路径获取项目的函数
    def get_item_from_path(self, path):
        path_dir, im_name = os.path.split(path)  # 分割路径和文件名
        img = Image.open(path).convert('RGB')  # 打开图像并转换为RGB格式
        img = np.array(img.getdata(), dtype=np.uint8).reshape(img.size[1], img.size[0], 3)  # 将图像数据转换为numpy数组

        if self.in_the_wild:  # 如果在wild
            img, parsing = self.preprocessor.forward(img)  # 使用预处理器处理图像
        else:  # 否则
            parsing_path = os.path.join(path_dir, 'parsings', im_name[:-4] + '.png')  # 获取解析文件的路径
            parsing = Image.open(parsing_path).convert('RGB')  # 打开解析文件并转换为RGB格式
            parsing = np.array(parsing.getdata(), dtype=np.uint8).reshape(parsing.size[1], parsing.size[0], 3)  # 将解析数据转换为numpy数组

        img = Image.fromarray(self.mask_image(img, parsing))  # 对图像进行遮罩处理
        img = self.transform(img).unsqueeze(0)  # 对图像进行转换并增加一个维度

        return {'Imgs': img,  # 返回图像
                'Paths': [path],  # 路径
                'Classes': torch.zeros(1, dtype=torch.int),  # 类别
                'Valid': True}  # 有效性

    # MulticlassUnalignedDataset类的一部分，主要用于获取数据集的项目、获取数据集的长度以及获取数据集的名称。
    # 获取数据集项目的函数，用于获取和处理多类非对齐数据集的项目，以便于在训练模型时使用
    def __getitem__(self, index):
        # 如果是训练阶段并且不获取样本
        if self.opt.isTrain and not self.get_samples:
            condition = True
            # 随机选择一个类别A
            self.class_A_idx = random.randint(0,self.numClasses - 1)
            self.class_A = self.active_classes_mapping[self.class_A_idx]
            # 确保类别A和类别B不同
            while condition:
                self.class_B_idx = random.randint(0,self.numClasses - 1)
                self.class_B = self.active_classes_mapping[self.class_B_idx]
                condition = self.class_A == self.class_B

            # 随机选择类别A和类别B的一个图像
            index_A = random.randint(0, self.sizes[self.class_A_idx] - 1)
            index_B = random.randint(0, self.sizes[self.class_B_idx] - 1)

            # 获取图像的路径和图像数据
            A_img_path = self.img_paths[self.class_A_idx][index_A]
            A_img = Image.open(A_img_path).convert('RGB')
            A_img = np.array(A_img.getdata(), dtype=np.uint8).reshape(A_img.size[1], A_img.size[0], 3)

            B_img_path = self.img_paths[self.class_B_idx][index_B]
            B_img = Image.open(B_img_path).convert('RGB')
            B_img = np.array(B_img.getdata(), dtype=np.uint8).reshape(B_img.size[1], B_img.size[0], 3)

            # 获取解析的路径和解析数据
            A_parsing_path = self.parsing_paths[self.class_A_idx][index_A]
            A_parsing = Image.open(A_parsing_path).convert('RGB')
            A_parsing = np.array(A_parsing.getdata(), dtype=np.uint8).reshape(A_parsing.size[1], A_parsing.size[0], 3)
            A_img = Image.fromarray(self.mask_image(A_img, A_parsing))

            B_parsing_path = self.parsing_paths[self.class_B_idx][index_B]
            B_parsing = Image.open(B_parsing_path).convert('RGB')
            B_parsing = np.array(B_parsing.getdata(), dtype=np.uint8).reshape(B_parsing.size[1], B_parsing.size[0], 3)
            B_img = Image.fromarray(self.mask_image(B_img, B_parsing))

            # numpy conversions are an annoying hack to form a PIL image with more than 3 channelsnumpy转换是一个恼人的hack，用于生成具有3个以上通道的PIL图像
            # 对图像进行转换
            A_img = self.transform(A_img)
            B_img = self.transform(B_img)

            # 返回图像、类别和路径
            return {'A': A_img, 'B': B_img,
                    "A_class": self.class_A_idx, "B_class": self.class_B_idx,
                    'A_paths': A_img_path, 'B_paths': B_img_path}

        else:  # in test mode, load one image from each class 在测试模式下，从每个类别加载一个图像
            i = self.class_counter % self.numClasses
            self.class_counter += 1

            # 如果获取样本，随机选择一个图像；否则，选择图像计数器指定的图像
            if self.get_samples:
                ind = random.randint(0, self.sizes[i] - 1)
            else:
                ind = self.img_counter if self.img_counter < self.sizes[i] else -1

            # 如果遍历完所有类别，图像计数器加1
            if i == self.numClasses - 1:
                self.img_counter += 1

            # 如果索引有效，获取图像和路径；否则，创建一个空图像和空路径
            if ind > -1:
                valid = True
                paths = self.img_paths[i][ind]
                img = Image.open(self.img_paths[i][ind]).convert('RGB')
                img = np.array(img.getdata(), dtype=np.uint8).reshape(img.size[1], img.size[0], 3)

                parsing_path = self.parsing_paths[i][ind]
                parsing = Image.open(parsing_path).convert('RGB')
                parsing = np.array(parsing.getdata(), dtype=np.uint8).reshape(parsing.size[1], parsing.size[0], 3)
                img = Image.fromarray(self.mask_image(img, parsing))

                img = self.transform(img)

            else:
                img = torch.zeros(3, self.opt.fineSize, self.opt.fineSize)
                paths = ''
                valid = False

            # 返回图像、路径、类别和有效性
            return {'Imgs': img,
                    'Paths': paths,
                    'Classes': i,
                    'Valid': valid}

    # 获取数据集长度的函数
    def __len__(self):
        if self.opt.isTrain:
            return round(sum(self.sizes) / 2)  # this determines how many iterations we make per epoch 这决定了我们每个周期进行多少次迭代
        elif self.in_the_wild:
            return 0
        else:
            return max(self.sizes) * self.numClasses

    # 获取数据集名称的函数
    def name(self):
        return 'MulticlassUnalignedDataset'
