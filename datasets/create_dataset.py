### Copyright (C) 2020 Roy Or-El. All rights reserved.
### Licensed under the CC BY-NC-SA 4.0 license (https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode).
import argparse  # 用于解析命令行参数
import PIL.Image as Image  # 用于处理图像
import os  # 用于处理文件和目录路径
import csv  # 用于读取和写入CSV文件
import shutil  # 用于高级文件操作，如复制和删除文件
from pdb import set_trace as st  # 用于调试

# 定义年龄分组
clusters = ['0-2','3-6','7-9','10-14','15-19',
            '20-29','30-39','40-49','50-69','70-120']

# 定义处理图像的函数
# 处理图像，并根据图像的元数据（如年龄、性别等）将其分类到不同的文件夹中。
def processIm(img_filename, phase, csv_row, num):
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


# 定义创建数据集的函数
def create_dataset(folder, labels_file, train_split):
    # 创建所有必要的子文件夹
    for clust in clusters:
        # 为每个年龄组和性别创建训练和测试文件夹
        trainMaleClusterPath = "males/train" + clust
        testMaleClusterPath = "males/test" + clust
        trainFemaleClusterPath = "females/train" + clust
        testFemleClusterPath = "females/test" + clust

        # 如果文件夹不存在，则创建文件夹
        if not os.path.isdir(trainMaleClusterPath):
            os.makedirs(trainMaleClusterPath)
            os.makedirs(os.path.join(trainMaleClusterPath,'parsings'))
            os.makedirs(testMaleClusterPath)
            os.makedirs(os.path.join(testMaleClusterPath,'parsings'))
            os.makedirs(trainFemaleClusterPath)
            os.makedirs(os.path.join(trainFemaleClusterPath,'parsings'))
            os.makedirs(testFemleClusterPath)
            os.makedirs(os.path.join(testFemleClusterPath,'parsings'))

    # 处理图像
    with open(labels_file,'r', newline='') as f:
        reader = csv.DictReader(f)
        for csv_row in reader:
            num = int(csv_row['image_number'])

            # 根据图像编号决定是训练集还是测试集
            if num < train_split:
                phase = 'train'
            else:
                phase = 'test'

            # 获取图像文件名
            subdir = str(num - (num % 1000)).zfill(5)
            img_filename = os.path.join(folder,subdir,str(num).zfill(5)+'.png')
            # 如果图像文件存在，则处理图像
            if os.path.isfile(img_filename):
                print('processing {}'.format(img_filename))
                processIm(img_filename, phase, csv_row, num)
            else:
                print('Image {}.png was not found'.format(str(num).zfill(5)))

# 主函数
if __name__ == '__main__':
    # 解析命令行参数
    argparser = argparse.ArgumentParser()  # 创建一个解析对象
    argparser.add_argument('--folder', type=str, default='../../FFHQ-Aging-Dataset/ffhq_aging256x256', help='Location of the raw FFHQ-Aging dataset')  # 添加一个命令行参数'--folder'，默认值为'../../FFHQ-Aging-Dataset/ffhq_aging256x256'
    argparser.add_argument('--labels_file', type=str, default='../../FFHQ-Aging-Dataset/ffhq_aging_labels.csv', help='Location of the raw FFHQ-Aging dataset')  # 添加一个命令行参数'--labels_file'，默认值为'../../FFHQ-Aging-Dataset/ffhq_aging_labels.csv'
    argparser.add_argument('--train_split', type=int, default=69000, help='number of images to allocate for training')  # 添加一个命令行参数'--train_split'，默认值为69000
    args = argparser.parse_args()  # 解析命令行参数
    # 获取命令行参数
    folder = args.folder  # 获取'--folder'参数的值
    labels_file = args.labels_file  # 获取'--labels_file'参数的值
    train_split = args.train_split  # 获取'--train_split'参数的值
    # 创建数据集
    create_dataset(folder, labels_file, train_split)  # 调用'create_dataset'函数，传入'folder'，'labels_file'和'train_split'参数
