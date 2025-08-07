### Copyright (C) 2020 Roy Or-El. All rights reserved.
### Licensed under the CC BY-NC-SA 4.0 license (https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode).
# 导入必要的库
import os
from PIL import Image
import torchvision.transforms as transforms
import numpy as np
import random
from pdb import set_trace as st

# 处理和转换图像数据，以便于在训练模型时使用
# 定义图像文件的扩展名
IMG_EXTENSIONS = [
    '.jpg', '.JPG', '.jpeg', '.JPEG',
    '.png', '.PNG',
]

# 定义函数，判断文件是否为图像文件
def is_image_file(filename):
    return any(filename.endswith(extension) for extension in IMG_EXTENSIONS)

# 定义函数，列出文件夹中的图像文件
def list_folder_images(dir, opt):
    images = []
    parsings = []
    assert os.path.isdir(dir), '%s is not a valid directory' % dir
    for fname in os.listdir(dir):
        if is_image_file(fname):
            path = os.path.join(dir, fname)
            # 确保图像有对应的解析文件
            parsing_fname = fname[:-3] + 'png'
            if os.path.isfile(os.path.join(dir, 'parsings', parsing_fname)):
                parsing_path = os.path.join(dir, 'parsings', parsing_fname)
                images.append(path)
                parsings.append(parsing_path)

    # 如果是FGNET测试，根据身份排序
    if 'fgnet' in opt.dataroot.lower():
        images.sort(key=str.lower)
        parsings.sort(key=str.lower)

    return images, parsings

# 定义函数，获取图像转换
def get_transform(opt, normalize=True):
    transform_list = []

    # 根据选项进行缩放和裁剪，或者只裁剪
    if opt.resize_or_crop == 'resize_and_crop':
        osize = [opt.loadSize, opt.loadSize]
        transform_list.append(transforms.Resize(osize, interpolation=Image.NEAREST))
        transform_list.append(transforms.RandomCrop(opt.fineSize))
    elif opt.resize_or_crop == 'crop':
        transform_list.append(transforms.RandomCrop(opt.fineSize))

    # 如果是训练阶段并且允许翻转，添加随机水平翻转
    if opt.isTrain and not opt.no_flip:
        transform_list.append(transforms.RandomHorizontalFlip())

    # 转换为张量
    transform_list += [transforms.ToTensor()]

    # 如果需要，进行归一化
    if normalize:
        mean = (0.5,)
        std = (0.5,)
        transform_list += [transforms.Normalize(mean,std)]

    # 返回组合的转换
    return transforms.Compose(transform_list)
