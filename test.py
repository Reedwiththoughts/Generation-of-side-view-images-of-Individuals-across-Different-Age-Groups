### Copyright (C) 2020 Roy Or-El. All rights reserved.
### Licensed under the CC BY-NC-SA 4.0 license (https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode).
import os
import scipy # this is to prevent a potential error caused by importing torch before scipy (happens due to a bad combination of torch & scipy versions)
from collections import OrderedDict
from options.test_options import TestOptions
from data.data_loader import CreateDataLoader
from models.models import create_model
import util.util as util
from util.visualizer import Visualizer
from util import html
import torch
from pdb import set_trace as st


def test(opt): # 定义测试函数，opt为测试选项
    opt.nThreads = 1   # test code only supports nThreads = 1 测试代码只支持nThreads = 1
    opt.batchSize = 1  # test code only supports batchSize = 1 测试代码只支持batchSize = 1
    opt.serial_batches = True  # no shuffle 不打乱数据
    opt.no_flip = True  # no flip 不翻转图像

    data_loader = CreateDataLoader(opt) # 创建数据加载器
    dataset = data_loader.load_data() # 加载数据
    dataset_size = len(data_loader) # 获取数据集大小
    print('#test batches = %d' % (int(dataset_size / len(opt.sort_order)))) # 打印测试批次数量
    visualizer = Visualizer(opt) # 创建可视化工具
    model = create_model(opt) # 创建模型
    model.eval() # 设置模型为评估模式

    # create webpage 创建网页
    if opt.random_seed != -1: # 如果随机种子不等于-1
        exp_dir = '%s_%s_seed%s' % (opt.phase, opt.which_epoch, str(opt.random_seed)) # 创建实验目录
    else:
        exp_dir = '%s_%s' % (opt.phase, opt.which_epoch) # 创建实验目录
    web_dir = os.path.join(opt.results_dir, opt.name, exp_dir) # 创建网页目录

    if opt.traverse or opt.deploy: # 如果选择遍历或部署
        if opt.traverse: # 如果选择遍历
            out_dirname = 'traversal' # 输出目录名为'traversal'
        else:
            out_dirname = 'deploy' # 输出目录名为'deploy'
        output_dir = os.path.join(web_dir,out_dirname) # 创建输出目录
        if not os.path.isdir(output_dir): # 如果输出目录不存在
            os.makedirs(output_dir) # 则创建输出目录

        for image_path in opt.image_path_list: # 对于图像路径列表中的每一个图像路径
            print(image_path) # 打印图像路径
            data = dataset.dataset.get_item_from_path(image_path) # 获取图像路径对应的数据
            visuals = model.inference(data) # 进行推理
            if opt.traverse and opt.make_video: # 如果选择遍历并制作视频
                out_path = os.path.join(output_dir, os.path.splitext(os.path.basename(image_path))[0] + '.mp4') # 创建输出路径
                visualizer.make_video(visuals, out_path) # 制作视频
            elif opt.traverse or (opt.deploy and opt.full_progression): # 如果选择遍历或（部署并全程）
                if opt.traverse and opt.compare_to_trained_outputs: # 如果选择遍历并与训练输出进行比较
                    out_path = os.path.join(output_dir, os.path.splitext(os.path.basename(image_path))[0] + '_compare_to_{}_jump_{}.png'.format(opt.compare_to_trained_class, opt.trained_class_jump)) # 创建输出路径
                else:
                    out_path = os.path.join(output_dir, os.path.splitext(os.path.basename(image_path))[0] + '.png') # 创建输出路径
                visualizer.save_row_image(visuals, out_path, traverse=opt.traverse) # 保存行图像
            else:
                out_path = os.path.join(output_dir, os.path.basename(image_path[:-4])) # 创建输出路径
                visualizer.save_images_deploy(visuals, out_path) # 保存部署图像
    else:
        webpage = html.HTML(web_dir, 'Experiment = %s, Phase = %s, Epoch = %s' % (opt.name, opt.phase, opt.which_epoch)) # 创建网页

        # test 测试
        for i, data in enumerate(dataset): # 对于数据集中的每一项
            if i >= opt.how_many: # 如果项数大于等于how_many
                break # 则跳出循环

            visuals = model.inference(data) # 进行推理
            img_path = data['Paths'] # 获取图像路径
            rem_ind = [] # 创建移除索引列表
            for i, path in enumerate(img_path): # 对于图像路径中的每一个路径
                if path != '': # 如果路径不为空
                    print('process image... %s' % path) # 打印处理图像的信息
                else:
                    rem_ind += [i] # 否则，将索引添加到移除索引列表

            for ind in reversed(rem_ind): # 对于移除索引列表中的每一个索引
                del img_path[ind] # 删除图像路径中的对应项

            visualizer.save_images(webpage, visuals, img_path) # 保存图像

            webpage.save() # 保存网页


if __name__ == "__main__": # 如果当前模块是主模块
    opt = TestOptions().parse(save=False) # 解析测试选项
    test(opt) # 测试模型