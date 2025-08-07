### Copyright (C) 2020 Roy Or-El. All rights reserved.
### Licensed under the CC BY-NC-SA 4.0 license (https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode).
import numpy as np
import os
import cv2
import time
import unidecode
from . import util
from . import html
from pdb import set_trace as st

# 定义了一个名为Visualizer的类，该类用于可视化训练过程中的结果。目的是为了在训练过程中进行可视化，包括保存图像和记录训练损失。
class Visualizer():
    def __init__(self, opt):
        # 构造函数，初始化一些参数和模型
        # opt: 一个包含各种选项的对象
        # self.opt = opt
        self.display_id = opt.display_id  # 显示的ID
        self.use_html = opt.isTrain and not opt.no_html  # 是否使用HTML进行可视化
        self.win_size = opt.display_winsize  # 窗口大小
        self.name = opt.name  # 名称
        self.numClasses = opt.numClasses  # 类别数量
        self.img_dir = os.path.join(opt.checkpoints_dir, opt.name, 'images')  # 图像的目录
        self.isTrain = opt.isTrain  # 是否处于训练模式
        if self.isTrain:
            self.save_freq = opt.save_display_freq  # 保存频率

        if self.display_id > 0:  # 如果显示的ID大于0
            import visdom  # 导入visdom库
            self.vis = visdom.Visdom(port = opt.display_port)  # 创建一个Visdom对象
            self.display_single_pane_ncols = opt.display_single_pane_ncols  # 单面板的列数

        if self.use_html:  # 如果使用HTML进行可视化
            self.web_dir = os.path.join(opt.checkpoints_dir, opt.name, 'web')  # 网页的目录
            self.img_dir = os.path.join(self.web_dir, 'images')  # 图像的目录
            print('create web directory %s...' % self.web_dir)  # 打印创建网页目录的信息
            util.mkdirs([self.web_dir, self.img_dir])  # 创建网页目录和图像目录
        self.log_name = os.path.join(opt.checkpoints_dir, opt.name, 'loss_log.txt')  # 日志文件的名称
        if self.isTrain:  # 如果处于训练模式
            with open(self.log_name, "a") as log_file:  # 打开日志文件
                now = time.strftime("%c")  # 获取当前时间
                log_file.write('================ Training Loss (%s) ================\n' % now)  # 写入训练损失


    # 定义了Visualizer类的一个方法，名为display_current_results，该方法用于在训练过程中显示当前的结果。目的是在训练过程中进行可视化，包括显示图像和对应的标签。
    # |visuals|: dictionary of images to display or save
    def display_current_results(self, visuals, it, classes, ncols):
        # 这个函数用于显示当前的结果
        # visuals: 一个字典，包含了要显示的图像
        # it: 当前的迭代次数
        # classes: 类别的名称
        # ncols: 列的数量

        if self.display_single_pane_ncols > 0:  # 如果设置了单面板的列数
            h, w = next(iter(visuals.values())).shape[:2]  # 获取第一张图像的高度和宽度
            table_css = """<style>
    table {border-collapse: separate; border-spacing:4px; white-space:nowrap; text-align:center}
    table td {width: %dpx; height: %dpx; padding: 4px; outline: 4px solid black}
    </style>""" % (w, h)  # 定义表格的CSS样式
            # ncols = self.display_single_pane_ncols
            title = self.name  # 设置标题为类的名称
            label_html = ''  # 初始化标签的HTML代码
            label_html_row = ''  # 初始化行的HTML代码
            nrows = int(np.ceil(len(visuals.items()) / ncols))  # 计算行的数量
            images = []  # 初始化图像列表
            idx = 0  # 初始化索引
            for label, image_numpy in visuals.items():  # 对于每一张图像
                label_html_row += '<td>%s</td>' % label  # 添加标签到行的HTML代码
                if image_numpy.ndim < 3:  # 如果图像是灰度图
                    image_numpy = np.expand_dims(image_numpy, 2)  # 在第三个维度上增加一个维度
                    image_numpy = np.tile(image_numpy, (1, 1, 3))  # 将图像复制三次，形成RGB图像

                images.append(image_numpy.transpose([2, 0, 1]))  # 将图像添加到图像列表
                idx += 1  # 更新索引
                if idx % ncols == 0:  # 如果已经添加了ncols张图像
                    label_html += '<tr>%s</tr>' % label_html_row  # 添加行的HTML代码到标签的HTML代码
                    label_html_row = ''  # 重置行的HTML代码
            white_image = np.ones_like(image_numpy.transpose([2, 0, 1]))*255  # 创建一个白色的图像
            while idx % ncols != 0:  # 如果图像的数量不是ncols的倍数
                images.append(white_image)  # 添加白色的图像到图像列表
                label_html_row += '<td></td>'  # 添加一个空的单元格到行的HTML代码
                idx += 1  # 更新索引
            if label_html_row != '':  # 如果行的HTML代码不为空
                label_html += '<tr>%s</tr>' % label_html_row  # 添加行的HTML代码到标签的HTML代码

            self.vis.images(images, nrow=ncols, win=self.display_id + 1,
                            padding=2, opts=dict(title=title + ' images'))  # 在Visdom中显示图像
            label_html = '<table>%s</table>' % label_html  # 将标签的HTML代码放入一个表格中
            self.vis.text(table_css + label_html, win = self.display_id + 2,
                        opts=dict(title=title + ' labels'))  # 在Visdom中显示标签
        else:  # 如果没有设置单面板的列数
            idx = 1  # 初始化索引
            for label, image_numpy in visuals.items():  # 对于每一张图像
                self.vis.image(image_numpy.transpose([2,0,1]), opts=dict(title=label),
                            win=self.display_id + idx)  # 在Visdom中显示图像
                idx += 1  # 更新索引


    # 定义了Visualizer类的四个方法，plot_current_errors，print_current_errors，save_matrix_image和save_row_image。
    # 主要目的是在训练过程中进行可视化，包括绘制当前的错误、打印当前的错误、保存矩阵图像和保存行图像。
    # errors: dictionary of error labels and values
    def plot_current_errors(self, epoch, counter_ratio, opt, errors):
        # 这个函数用于在Visdom中绘制当前的错误
        # epoch: 当前的训练轮数
        # counter_ratio: 计数器的比例
        # opt: 一个包含各种选项的对象
        # errors: 一个包含错误信息的字典

        if not hasattr(self, 'plot_data'):  # 如果没有plot_data属性
            self.plot_data = {'X':[],'Y':[], 'legend':list(errors.keys())}  # 初始化plot_data属性
        self.plot_data['X'].append(epoch + counter_ratio)  # 添加当前的训练轮数和计数器的比例到X轴的数据
        self.plot_data['Y'].append([errors[k] for k in self.plot_data['legend']])  # 添加当前的错误到Y轴的数据
        self.vis.line(  # 在Visdom中绘制折线图
            X=np.stack([np.array(self.plot_data['X'])]*len(self.plot_data['legend']),1),  # X轴的数据
            Y=np.array(self.plot_data['Y']),  # Y轴的数据
            opts={  # 选项
                'title': self.name + ' loss over time',  # 标题
                'legend': self.plot_data['legend'],  # 图例
                'xlabel': 'epoch',  # X轴的标签
                'ylabel': 'loss'},  # Y轴的标签
            win=self.display_id)  # 窗口的ID

    # errors: same format as |errors| of plotCurrentErrors
    def print_current_errors(self, epoch, i, errors, t):
        # 这个函数用于打印当前的错误
        # epoch: 当前的训练轮数
        # i: 当前的迭代次数
        # errors: 一个包含错误信息的字典
        # t: 当前的时间

        message = '(epoch: %d, iters: %d, time: %.3f) ' % (epoch, i, t)  # 初始化消息
        for k, v in errors.items():  # 对于每一个错误
            message += '%s: %.3f ' % (k, v)  # 添加错误到消息

        print(message)  # 打印消息
        with open(self.log_name, "a") as log_file:  # 打开日志文件
            log_file.write('%s\n' % message)  # 将消息写入日志文件

    def save_matrix_image(self, visuals, epoch):
        # 这个函数用于保存矩阵图像
        # visuals: 一个包含图像的列表
        # epoch: 当前的训练轮数

        for i in range(len(visuals)):  # 对于每一张图像
            visual = visuals[i]  # 获取当前的图像
            orig_img = visual['orig_img_cls_' + str(i)]  # 获取原始的图像
            curr_row_img = orig_img  # 初始化当前的行图像
            for cls in range(self.numClasses):  # 对于每一个类别
                next_im = visual['tex_trans_to_class_' + str(cls)]  # 获取下一张图像
                curr_row_img = np.concatenate((curr_row_img, next_im), 1)  # 将下一张图像添加到当前的行图像

            if i == 0:  # 如果是第一张图像
                matrix_img = curr_row_img  # 初始化矩阵图像
            else:  # 如果不是第一张图像
                matrix_img = np.concatenate((matrix_img, curr_row_img), 0)  # 将当前的行图像添加到矩阵图像

        if epoch != 'latest':  # 如果训练轮数不是最新的
            epoch_txt = 'epoch_' + str(epoch)  # 设置训练轮数的文本
        else:  # 如果训练轮数是最新的
            epoch_txt = epochs  # 设置训练轮数的文本

        image_path = os.path.join(self.img_dir,'sample_batch_{}.png'.format(epoch_txt))  # 设置图像的路径
        util.save_image(matrix_img, image_path)  # 保存图像

    def save_row_image(self, visuals, image_path, traverse=False):
        # 这个函数用于保存行图像
        # visuals: 一个包含图像的列表
        # image_path: 图像的路径
        # traverse: 是否遍历，默认为False

        visual = visuals[0]  # 获取第一张图像
        orig_img = visual['orig_img']  # 获取原始的图像
        h, w, c = orig_img.shape  # 获取图像的高度、宽度和通道数
        traversal_img = np.concatenate((orig_img, np.full((h, 10, c), 255, dtype=np.uint8)), 1)  # 初始化遍历的图像
        if traverse:  # 如果需要遍历
            out_classes = len(visual) - 1  # 设置输出的类别数量
        else:  # 如果不需要遍历
            out_classes = self.numClasses  # 设置输出的类别数量
        for cls in range(out_classes):  # 对于每一个类别
            next_im = visual['tex_trans_to_class_' + str(cls)]  # 获取下一张图像
            traversal_img = np.concatenate((traversal_img, next_im), 1)  # 将下一张图像添加到遍历的图像

        util.save_image(traversal_img, image_path)  # 保存图像

    # 这段代码定义了Visualizer类的三个方法，make_video，save_images_deploy和save_images
    # 的主要目的是在训练过程中进行可视化，包括将一系列图像保存为视频、将图像保存到磁盘和将图像保存到网页。
    def make_video(self, visuals, video_path):
        # 这个函数用于将一系列图像保存为视频
        # visuals: 一个包含图像的列表
        # video_path: 视频的保存路径

        fps = 20#25  # 视频的帧率
        visual = visuals[0]  # 获取第一张图像
        orig_img = visual['orig_img']  # 获取原始的图像
        h, w = orig_img.shape[0], orig_img.shape[1]  # 获取图像的高度和宽度
        writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w,h))  # 创建一个VideoWriter对象
        out_classes = len(visual) - 1  # 获取输出的类别数量
        for cls in range(out_classes):  # 对于每一个类别
            next_im = visual['tex_trans_to_class_' + str(cls)]  # 获取下一张图像
            writer.write(next_im[:,:,::-1])  # 将图像写入视频

        writer.release()  # 释放VideoWriter对象

    # 将一系列图像保存为视频、将图像保存到磁盘和将图像保存到网页。
    # save image to the disk
    def save_images_deploy(self, visuals, image_path):
        # 这个函数用于将图像保存到磁盘
        # visuals: 一个包含图像的列表
        # image_path: 图像的保存路径

        for i in range(len(visuals)):  # 对于每一张图像
            visual = visuals[i]  # 获取当前的图像
            for label, image_numpy in visual.items():  # 对于每一个标签和对应的图像
                save_path = '%s_%s.png' % (image_path, label)  # 设置保存路径
                util.save_image(image_numpy, save_path)  # 保存图像

    # save image to the disk
    def save_images(self, webpage, visuals, image_path, gt_visuals=None, gt_path=None):
        # 这个函数用于将图像保存到网页
        # webpage: 一个WebPage对象
        # visuals: 一个包含图像的列表
        # image_path: 图像的保存路径
        # gt_visuals: 一个包含真实图像的列表，可选
        # gt_path: 真实图像的保存路径，可选

        cols = self.numClasses+1  # 列的数量
        image_dir = webpage.get_image_dir()  # 获取图像的目录
        if gt_visuals == None or gt_path == None:  # 如果没有提供真实图像或真实图像的保存路径
            for i in range(len(visuals)):  # 对于每一张图像
                visual = visuals[i]  # 获取当前的图像
                short_path = os.path.basename(image_path[i])  # 获取图像路径的文件名
                name = unidecode.unidecode(os.path.splitext(short_path)[0]) #removes accents which cause html load error 获取文件名的无音标版本
                webpage.add_header(name)  # 在网页中添加标题
                ims = []  # 初始化图像列表
                txts = []  # 初始化文本列表
                links = []  # 初始化链接列表
                for label, image_numpy in visual.items():  # 对于每一个标签和对应的图像
                    image_name = '%s_%s.png' % (name, label)  # 设置图像的名称
                    save_path = os.path.join(image_dir, image_name)  # 设置保存路径
                    util.save_image(image_numpy, save_path)  # 保存图像

                    ims.append(image_name)  # 将图像的名称添加到图像列表
                    txts.append(label)  # 将标签添加到文本列表
                    links.append(image_name)  # 将图像的名称添加到链接列表

                webpage.add_images(ims, txts, links, width=self.win_size,cols=cols)  # 在网页中添加图像
        else:
            batchSize = len(image_path)  # 获取批量大小

            # save ground truth images
            # 这段代码定义了Visualizer类的save_images方法，该方法用于将图像保存到网页
            # 如果提供了真实图像的路径
            if gt_path is not None:
                gt_short_path = os.path.basename(gt_path[0])  # 获取真实图像路径的文件名
                gt_name = os.path.splitext(gt_path)[0]  # 获取文件名的无扩展名版本
                gt_ims = []  # 初始化真实图像列表
                gt_txts = []  # 初始化真实文本列表
                gt_links = []  # 初始化真实链接列表
                for label, image_numpy in gt_visuals.items():  # 对于每一个标签和对应的真实图像
                    image_name = '%s_%s.png' % (gt_name, label)  # 设置图像的名称
                    save_path = os.path.join(image_dir, image_name)  # 设置保存路径
                    util.save_image(image_numpy, save_path)  # 保存图像

                    gt_ims.append(image_name)  # 将图像的名称添加到真实图像列表
                    gt_txts.append(label)  # 将标签添加到真实文本列表
                    gt_links.append(image_name)  # 将图像的名称添加到真实链接列表

            for i in range(batchSize):  # 对于每一张图像
                short_path = os.path.basename(image_path[i])  # 获取图像路径的文件名
                name = os.path.splitext(short_path)[0]  # 获取文件名的无扩展名版本

                # webpage.add_header(name)
                ims = []  # 初始化图像列表
                txts = []  # 初始化文本列表
                links = []  # 初始化链接列表

                for label, image_numpy in visuals[i].items():  # 对于每一个标签和对应的图像
                    image_name = '%s_%s.png' % (name, label)  # 设置图像的名称
                    save_path = os.path.join(image_dir, image_name)  # 设置保存路径
                    util.save_image(image_numpy, save_path)  # 保存图像

                    ims.append(image_name)  # 将图像的名称添加到图像列表
                    txts.append(label)  # 将标签添加到文本列表
                    links.append(image_name)  # 将图像的名称添加到链接列表
                print("saving results for: " + name)  # 打印保存结果的信息

                if gt_path is not None:  # 如果提供了真实图像的路径
                    webpage.add_header(gt_name)  # 在网页中添加真实图像的标题
                    webpage.add_images(gt_ims, gt_txts, gt_links, width=self.win_size, cols=batchSize)  # 在网页中添加真实图像

                webpage.add_header(name)  # 在网页中添加标题
                webpage.add_images(ims, txts, links, width=self.win_size, cols=self.numClasses + 1)  # 在网页中添加图像

