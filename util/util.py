### Copyright (C) 2020 Roy Or-El. All rights reserved.
### Licensed under the CC BY-NC-SA 4.0 license (https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode).
import os  # 导入os库，用于操作系统相关的操作，如读写文件
import html  # 导入html库，用于处理HTML文本
import glob  # 导入glob库，用于查找符合特定规则的文件路径名
import uuid  # 导入uuid库，用于生成唯一的标识符
import hashlib  # 导入hashlib库，用于哈希函数
import requests  # 导入requests库，用于发送HTTP请求
import torch  # 导入torch库，用于深度学习和机器学习
import zipfile  # 导入zipfile库，用于处理ZIP文件
import numpy as np  # 导入numpy库，用于处理大型、多维数组和矩阵的数学运算
from tqdm import tqdm  # 从tqdm库中导入tqdm函数，用于显示进度条
from PIL import Image  # 从PIL库中导入Image模块，用于处理图像
from pdb import set_trace as st  # 从pdb库中导入set_trace函数，并将其重命名为st，用于调试

# 下面定义了几个字典，每个字典都包含了一个预训练模型的元数据
# 元数据包括文件的下载链接、备用下载链接、文件路径、文件大小和文件的MD5哈希值
males_model_spec = dict(file_url='https://drive.google.com/uc?id=1MsXN54hPi9PWDmn1HKdmKfv-J5hWYFVZ',
                        alt_url='https://grail.cs.washington.edu/projects/lifespan_age_transformation_synthesis/pretrained_models/males_model.zip',
                        file_path='checkpoints/males_model.zip', file_size=213175683, file_md5='0079186147ec816176b946a073d1f396')  # 男性模型的元数据
females_model_spec = dict(file_url='https://drive.google.com/uc?id=1LNm0zAuiY0CIJnI0lHTq1Ttcu9_M1NAJ',
                          alt_url='https://grail.cs.washington.edu/projects/lifespan_age_transformation_synthesis/pretrained_models/females_model.zip',
                          file_path='checkpoints/females_model.zip', file_size=213218113, file_md5='0675f809413c026170cf1f22b27f3c5d')  # 女性模型的元数据
resnet_file_spec = dict(file_url='https://drive.google.com/uc?id=1oRGgrI4KNdefbWVpw0rRkEP1gbJIRokM',
                        alt_url='https://grail.cs.washington.edu/projects/lifespan_age_transformation_synthesis/pretrained_models/R-101-GN-WS.pth.tar',
                        file_path='deeplab_model/R-101-GN-WS.pth.tar', file_size=178260167, file_md5='aa48cc3d3ba3b7ac357c1489b169eb32')  # ResNet模型的元数据
deeplab_file_spec = dict(file_url='https://drive.google.com/uc?id=1w2XjDywFr2NjuUWaLQDRktH7VwIfuNlY',
                         alt_url='https://grail.cs.washington.edu/projects/lifespan_age_transformation_synthesis/pretrained_models/deeplab_model.pth',
                         file_path='deeplab_model/deeplab_model.pth', file_size=464446305, file_md5='8e8345b1b9d95e02780f9bed76cc0293')  # DeepLab模型的元数据
predictor_file_spec = dict(file_url='https://drive.google.com/uc?id=1fhq5lvWy-rjrzuHdMoZfLsULvF0gJGwD',
                           alt_url='https://grail.cs.washington.edu/projects/lifespan_age_transformation_synthesis/pretrained_models/shape_predictor_68_face_landmarks.dat',
                           file_path='util/shape_predictor_68_face_landmarks.dat', file_size=99693937, file_md5='73fde5e05226548677a050913eed4e04')  # 面部特征预测器的元数据

# 这段代码的主要目的是为了在后续的代码中处理图像、创建必要的目录和下载预训练模型。这些模型可以用于生成不同年龄的人的正脸图片。
# 每个模型都有一个主要的下载链接和一个备用的下载链接，以及文件的路径。这些信息可以用于下载文件，并验证文件的完整性和正确性。
# 如果下载失败，代码会尝试从备用服务器下载。下载完成后，代码会解压缩ZIP文件，并删除ZIP文件。对于每个模型，都会打印出相应的状态信息。
# 这样，用户可以清楚地知道每个步骤的进度。最后，代码会创建必要的目录，以便保存下载的文件和生成的图像。这些目录的路径可以是一个字符串，也可以是一个字符串列表。
# 如果目录已经存在，代码不会再次创建。这样可以避免因重复创建目录而产生的错误。在处理图像时，代码会将PyTorch张量转换为NumPy数组，以便可以将其保存为图像。
# 这个过程中，代码会根据张量的维度，使用不同的方法将其转换为NumPy数组。然后，代码会将NumPy数组转换为指定的数据类型，并返回。
# 这样，用户可以根据需要，选择保存为不同类型的图像。例如，用户可以选择保存为8位无符号整数类型的图像，也可以选择保存为32位浮点数类型的图像。
# 这为用户提供了更大的灵活性，使得代码可以适应更多的应用场景。总的来说，这段代码提供了一种高效、灵活和易于使用的方法，用于处理图像、创建目录和下载预训练模型。
# Converts a Tensor into a Numpy array
# |imtype|: the desired type of the converted numpy array
def tensor2im(image_tensor, imtype=np.uint8, normalize=True):
    # 这个函数将PyTorch张量转换为NumPy数组，以便可以将其保存为图像
    # image_tensor: 输入的PyTorch张量
    # imtype: 输出图像的数据类型，默认为np.uint8
    # normalize: 是否将张量标准化到[0,255]范围，默认为True

    im_sz = image_tensor.size()  # 获取张量的大小
    ndims = image_tensor.dim()  # 获取张量的维度

    # 根据张量的维度，使用不同的方法将其转换为NumPy数组
    if ndims == 2:
        image_numpy = image_tensor.cpu().float().numpy()
        image_numpy = (image_numpy + 1) / 2.0 * 255.0
    elif ndims == 3:
        image_numpy = image_tensor.cpu().float().numpy()
        image_numpy = (np.transpose(image_numpy, (1, 2, 0)) + 1) / 2.0 * 255.0
    elif ndims == 4 and im_sz[0] == 1:
        image_numpy = image_tensor[0].cpu().float().numpy()
        image_numpy = (np.transpose(image_numpy, (1, 2, 0)) + 1) / 2.0 * 255.0
    elif ndims == 4:
        image_numpy = image_tensor.cpu().float().numpy()
        image_numpy = (np.transpose(image_numpy, (0, 2, 3, 1)) + 1) / 2.0 * 255.0
    else: # ndims == 5
        image_numpy = image_tensor.cpu().float().numpy()
        image_numpy = (np.transpose(image_numpy, (0, 1, 3, 4, 2)) + 1) / 2.0 * 255.0

    return image_numpy.astype(imtype)  # 将NumPy数组转换为指定的数据类型并返回

def save_image(image_numpy, image_path):
    # 这个函数将NumPy数组保存为图像
    # image_numpy: 输入的NumPy数组
    # image_path: 图像的保存路径

    image_pil = Image.fromarray(image_numpy)  # 将NumPy数组转换为PIL图像
    image_pil.save(image_path)  # 保存图像

def mkdirs(paths):
    # 这个函数创建一个或多个目录
    # paths: 要创建的目录的路径，可以是一个字符串或一个字符串列表

    if isinstance(paths, list) and not isinstance(paths, str):  # 如果paths是一个列表
        for path in paths:  # 对列表中的每个路径
            mkdir(path)  # 创建目录
    else:  # 如果paths是一个字符串
        mkdir(paths)  # 创建目录

def mkdir(path):
    # 这个函数创建一个目录
    # path: 要创建的目录的路径

    if not os.path.exists(path):  # 如果目录不存在
        os.makedirs(path)  # 创建目录

def download_pretrained_models():
    # 这个函数下载预训练模型
    # 首先尝试从Google Drive下载，如果失败，则从备用服务器下载
    # 下载完成后，解压缩ZIP文件，并删除ZIP文件
    # 对于每个模型，都打印出相应的状态信息

    # 下载男性模型
    print('Downloading males model')
    with requests.Session() as session:
        try:
            download_file(session, males_model_spec)
        except:
            print('Google Drive download failed.\n' \
                  'Trying do download from alternate server')
            download_file(session, males_model_spec, use_alt_url=True)

    # 解压缩男性模型的ZIP文件
    print('Extracting males model zip file')
    with zipfile.ZipFile('./checkpoints/males_model.zip','r') as zip_fname:
        zip_fname.extractall('./checkpoints')

    print('Done!')
    os.remove(males_model_spec['file_path'])

    # 下载女性模型
    print('Downloading females model')
    with requests.Session() as session:
        try:
            download_file(session, females_model_spec)
        except:
            print('Google Drive download failed.\n' \
                  'Trying do download from alternate server')
            download_file(session, females_model_spec, use_alt_url=True)

    # 解压缩女性模型的ZIP文件
    print('Extracting females model zip file')
    with zipfile.ZipFile('./checkpoints/females_model.zip','r') as zip_fname:
        zip_fname.extractall('./checkpoints')

    print('Done!')
    os.remove(females_model_spec['file_path'])

    # 下载面部特征预测器
    print('Downloading face landmarks shape predictor')
    with requests.Session() as session:
        try:
            download_file(session, predictor_file_spec)
        except:
            print('Google Drive download failed.\n' \
                  'Trying do download from alternate server')
            download_file(session, predictor_file_spec, use_alt_url=True)

    print('Done!')

    # 下载DeeplabV3的ResNet模型参数
    print('Downloading DeeplabV3 backbone Resnet Model parameters')
    with requests.Session() as session:
        try:
            download_file(session, resnet_file_spec)
        except:
            print('Google Drive download failed.\n' \
                  'Trying do download from alternate server')
            download_file(session, resnet_file_spec, use_alt_url=True)

    print('Done!')

    # 下载DeeplabV3的模型参数
    print('Downloading DeeplabV3 Model parameters')
    with requests.Session() as session:
        try:
            download_file(session, deeplab_file_spec)
        except:
            print('Google Drive download failed.\n' \
                  'Trying do download from alternate server')
            download_file(session, deeplab_file_spec, use_alt_url=True)

    print('Done!')

# 这段代码的主要目的是为了下载预训练模型。这些模型可以用于生成不同年龄的人的正脸图片。每个模型都有一个主要的下载链接和一个备用的下载链接，以及文件的路径、大小和MD5哈希值。
# 这些信息可以用于下载文件，并验证文件的完整性和正确性。如果下载失败，代码会尝试从备用服务器下载。
# 下载完成后，代码会将临时文件重命名为正确的文件名，并尝试清理任何剩余的临时文件。对于每个模型，都会显示一个进度条，以便用户可以清楚地知道每个步骤的进度。

def download_file(session, file_spec, use_alt_url=False, chunk_size=128, num_attempts=10):
    # 这个函数用于下载文件
    # session: 一个requests.Session对象，用于发送HTTP请求
    # file_spec: 一个字典，包含了文件的元数据，如下载链接、备用下载链接、文件路径、文件大小和文件的MD5哈希值
    # use_alt_url: 一个布尔值，表示是否使用备用下载链接，默认为False
    # chunk_size: 下载文件时的块大小，默认为128KB
    # num_attempts: 下载文件的尝试次数，默认为10次

    file_path = file_spec['file_path']  # 获取文件路径
    if use_alt_url:  # 如果使用备用下载链接
        file_url = file_spec['alt_url']  # 获取备用下载链接
    else:  # 如果不使用备用下载链接
        file_url = file_spec['file_url']  # 获取主要下载链接

    file_dir = os.path.dirname(file_path)  # 获取文件目录
    tmp_path = file_path + '.tmp.' + uuid.uuid4().hex  # 创建一个临时文件路径
    if file_dir:  # 如果文件目录存在
        os.makedirs(file_dir, exist_ok=True)  # 创建文件目录

    progress_bar = tqdm(total=file_spec['file_size'], unit='B', unit_scale=True)  # 创建一个进度条
    for attempts_left in reversed(range(num_attempts)):  # 对每次尝试
        data_size = 0  # 初始化下载的数据大小为0
        progress_bar.reset()  # 重置进度条
        try:
            # 下载文件
            data_md5 = hashlib.md5()  # 创建一个MD5哈希对象
            with session.get(file_url, stream=True) as res:  # 发送GET请求，并以流的方式获取响应内容
                res.raise_for_status()  # 如果响应的状态码不是200，抛出一个异常
                with open(tmp_path, 'wb') as f:  # 打开临时文件
                    for chunk in res.iter_content(chunk_size=chunk_size<<10):  # 对响应内容的每个块
                        progress_bar.update(len(chunk))  # 更新进度条
                        f.write(chunk)  # 将块写入临时文件
                        data_size += len(chunk)  # 更新下载的数据大小
                        data_md5.update(chunk)  # 更新MD5哈希值

            # 验证下载的文件
            if 'file_size' in file_spec and data_size != file_spec['file_size']:  # 如果文件大小不正确
                raise IOError('Incorrect file size', file_path)  # 抛出一个异常
            if 'file_md5' in file_spec and data_md5.hexdigest() != file_spec['file_md5']:  # 如果文件的MD5哈希值不正确
                raise IOError('Incorrect file MD5', file_path)  # 抛出一个异常
            break  # 如果文件下载和验证都成功，跳出循环

        except:  # 如果发生异常
            # 如果这是最后一次尝试，抛出异常
            if not attempts_left:
                raise

            # 处理Google Drive的病毒检查提示
            if data_size > 0 and data_size < 8192:  # 如果下载的数据大小在0到8192字节之间
                with open(tmp_path, 'rb') as f:  # 打开临时文件
                    data = f.read()  # 读取文件内容
                links = [html.unescape(link) for link in data.decode('utf-8').split('"') if 'export=download' in link]  # 获取所有包含'export=download'的链接
                if len(links) == 1:  # 如果只有一个链接
                    file_url = requests.compat.urljoin(file_url, links[0])  # 更新文件的下载链接
                    continue  # 继续下一次尝试

    progress_bar.close()  # 关闭进度条

    # 将临时文件重命名为正确的文件名
    os.replace(tmp_path, file_path)  # 原子操作

    # 尝试清理任何剩余的临时文件
    for filename in glob.glob(file_path + '.tmp.*'):  # 对每个临时文件
        try:
            os.remove(filename)  # 删除临时文件
        except:
            pass
