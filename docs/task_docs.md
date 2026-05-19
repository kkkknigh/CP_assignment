# 代码说明
## 准备说明
### 0.1 环境

在项目根目录运行所有命令。

安装python依赖：

```bash
pip install numpy opencv-python torch torchvision Pillow scipy scikit-image h5py
```

其中：

- Task 1 和 Task 2 主要用到 `numpy`、`opencv-python`、`torch`。
- Task 3 还会直接调用第三方代码，因此额外需要 `torchvision`、`Pillow`、`scipy`、`scikit-image`、`h5py`。
- Task 2 默认使用 CUDA。Task 3 调用的预训练模型也默认使用 CUDA。

### 0.2 代码结构

- `code/task1.py`：Task 1 入口。
- `code/task2.py`：Task 2 入口。
- `code/task3.py`：Task 3 入口。
- `code/utils.py`：图像读取、gamma 变换、坐标恢复、结果保存。
- `code/cores/blinn_phong.py`：Blinn-Phong 渲染实现，包括 numpy 和 PyTorch 两版。
- `code/cores/optimization.py`：Task 2 中的张量准备、光源初始化、损失函数和优化步骤。

### 0.3 输入数据

公共输入位于 `input/`；

Task 3 还需要外部预训练模型，固定目录如下：

- `third_party/InverseRenderingOfIndoorScene/`
- `third_party/models/`

代码克隆到`third_party/`下：

```bash
git clone https://github.com/lzqsd/InverseRenderingOfIndoorScene.git third_party/InverseRenderingOfIndoorScene
```

模型下载：

- https://cseweb.ucsd.edu/~viscomp/projects/CVPR20InverseIndoor/models.zip

下载后解压 `models.zip` 到 `third_party/` 下。

## Task 1

```bash
python code/task1.py
```

脚本会依次处理 `task1-0.txt` 到 `task1-3.txt` 四组光源参数。

输出位于 `output/task1/`：

- `task1-0.png` 到 `task1-3.png`：四组光源对应的最终渲染图。
- `task1-shading-diffuse-0.png` 到 `task1-shading-diffuse-3.png`：漫反射 shading 图。
- `task1-shading-specular-0.png` 到 `task1-shading-specular-3.png`：镜面反射 shading 图。

## Task 2 

```bash
python code/task2.py
```

脚本会依次处理 `task2-0.png` 到 `task2-3.png` 四张目标图像。

输出位于 `output/task2/`：

- `task2-0.txt` 到 `task2-3.txt`：估计出的两个点光源参数。
- `task2_compare/compare-0.png` 到 `compare-3.png`：重建对比图。

## Task 3 

```bash
python code/task3.py
```

脚本内部固定使用预训练模型：

- BRDF 模型：`third_party/models/check_cascade0_w320_h240`
- 光照模型：`third_party/models/check_cascadeLight0_sg12_offset1.0`
- 输入尺寸：`320 x 240`

输出位于 `output/task3/`：

- `main_xml/scene_0/` 到 `scene_3/`：整理后的模型输入，对应 Task 1 的 4 张渲染图。
- `test.txt`：第三方模型读取的测试场景列表，内容为 `scene_0` 到 `scene_3`。
- `results/`：第三方模型输出的预测结果。
- `compare/compare-0.png` 到 `compare-3.png`：输入图、模型重建图和差异图。
