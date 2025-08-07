### Copyright (C) 2020 Roy Or-El. All rights reserved.
### Licensed under the CC BY-NC-SA 4.0 license (https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode).
# 导入必要的库
import dominate
import math
from dominate.tags import *
import os

# 定义了一个名为HTML的类，用于创建一个HTML文件，该文件可以显示一组图像并提供相关的文本和链接。
# 定义HTML类
class HTML:
    # 初始化函数
    def __init__(self, web_dir, title, refresh=0):
        self.title = title  # 网页标题
        self.web_dir = web_dir  # 网页目录
        self.img_dir = os.path.join(self.web_dir, 'images')  # 图像目录
        # 如果网页目录不存在，则创建
        if not os.path.exists(self.web_dir):
            os.makedirs(self.web_dir)
        # 如果图像目录不存在，则创建
        if not os.path.exists(self.img_dir):
            os.makedirs(self.img_dir)

        # 创建dominate文档
        self.doc = dominate.document(title=title)
        # 如果需要定时刷新，则添加meta标签
        if refresh > 0:
            with self.doc.head:
                meta(http_equiv="refresh", content=str(refresh))

    # 获取图像目录
    def get_image_dir(self):
        return self.img_dir

    # 添加标题
    def add_header(self, str):
        with self.doc:
            h3(str)

    # 添加表格
    def add_table(self, border=1):
        self.t = table(border=border, style="table-layout: fixed;")
        self.doc.add(self.t)

    # 添加图像
    def add_images(self, ims, txts, links, width=512, cols=0):
        imNum = len(ims)  # 图像数量
        self.add_table()  # 添加表格
        with self.t:
            # 如果没有指定列数，则所有图像放在一行
            if cols == 0:
                with tr():
                    for im, txt, link in zip(ims, txts, links):
                        with td(style="word-wrap: break-word;", halign="center", valign="top"):
                            with p():
                                with a(href=os.path.join('images', link)):
                                    img(style="width:%dpx" % width, src=os.path.join('images', im))
                                br()
                                p(txt)
            else:
                # 如果指定了列数，则按照列数排列图像
                rows = int(math.ceil(float(imNum) / float(cols)))
                for i in range(rows):
                    with tr():
                        for j in range(cols):
                            im = ims[i*cols + j]
                            txt = txts[i*cols + j]
                            link = links[i*cols + j]
                            with td(style="word-wrap: break-word;", halign="center", valign="top"):
                                with p():
                                    with a(href=os.path.join('images', link)):
                                        img(style="width:%dpx" % width, src=os.path.join('images', im))
                                    br()
                                    p(txt)

    # 保存HTML文件
    def save(self):
        html_file = '%s/index.html' % self.web_dir  # HTML文件路径
        f = open(html_file, 'wt')  # 打开文件
        f.write(self.doc.render())  # 写入HTML内容
        f.close()  # 关闭文件


# 测试代码
if __name__ == '__main__':
    html = HTML('web/', 'test_html')  # 创建HTML对象
    html.add_header('hello world')  # 添加标题

    ims = []  # 图像列表
    txts = []  # 文本列表
    links = []  # 链接列表
    for n in range(4):
        ims.append('image_%d.png' % n)
        txts.append('text_%d' % n)
        links.append('image_%d.png' % n)
    html.add_images(ims, txts, links)  # 添加图像
    html.save()  # 保存HTML文件
