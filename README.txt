环境配置：
运行Python模版代码至少需要安装numpy和opencv-python库，其余库可按需安装。

附件说明：
code/task1.py    任务一对应的Python模板代码，包含文档中的常数及数据输入输出方法
code/task2.py    任务二对应的Python模板代码，包含文档中的常数及数据输入输出方法
input/depth.png    16-bit单通道深度图，分辨率1024x1024，[0,65535]线性映射为[0.0,10.0] m
input/normal.png    16-bit三通道法线图，BGR三通道分别表示XYZ坐标的法线分量，分辨率1024x1024，[0,65535]线性映射为[-1.0,1.0]
input/diffuse.png    8-bit三通道漫反射率图，分辨率1024x1024，[0,255]线性映射为[0.0,1.0]
input/specular.png    8-bit三通道镜面射率图，分辨率1024x1024，[0,255]线性映射为[0.0,1.0]
input/roughness.png    8-bit单通道光滑度图，分辨率1024x1024，[0,255]线性映射为[0.0,100.0]
input/task1-{0, 1, 2, 3}.txt    任务一的输入数据，每个文件两行，每行6个空格分隔浮点数，表示每个光源的XYZ位置和RGB发光强度（X Y Z B G R），注意图形计算中常用BGR的三通道颜色顺序
output/task1-shading-diffuse-0.png    任务一的样例输出，便于调试代码
output/task1-shading-specular-0.png    任务一的样例输出，便于调试代码
output/task1-0.png    任务一的样例输出，便于调试代码
input/task2-{0, 1, 2, 3}.png    任务二的输入数据，8-bit三通道渲染结果图
output/task2-0.txt    任务二的样例输出，便于调试代码，每个文件两行，每行6个空格分隔浮点数，表示每个光源的XYZ位置和RGB发光强度（X Y Z B G R），注意图形计算中常用BGR的三通道颜色顺序

其他说明：
The scene comes from AI2-THOR dataset. https://ai2thor.allenai.org/.
