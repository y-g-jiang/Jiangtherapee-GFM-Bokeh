# Jiangtherapee-GFM-Bokeh

**Jiangtherapee Bokeh Lab** 是一个从单张照片换光圈、模拟镜头和轻微移焦的研究项目。可以直接输入已有明显散景的照片。默认目标为 Leica APO-Summicron-M 35 mm f/2 ASPH.（35 AA）全开，保留原构图。切换目标镜头改变的是光学响应，不会自动裁切或更换透视。

[数学推导](docs/inference.md) · [模拟、失败样例和小网络对照](docs/experiments.md) · [JCam 实验版构建](docs/mobile.md)

## 在 Windows 上使用

准备 64 位 Python 3.10 或 3.11（含 py 启动器）、Git、Node.js 和支持 CUDA 12.4 的 NVIDIA 显卡驱动。RAW 另需本机安装 Adobe DNG Converter。CPU 模式可通过 `setup.cmd -CPU` 选择，未经完整耗时评估。

~~~powershell
git clone https://github.com/y-g-jiang/Jiangtherapee-GFM-Bokeh.git
cd Jiangtherapee-GFM-Bokeh
.\setup.cmd
.\Jiangtherapee-Bokeh-Lab.exe
~~~

安装脚本在仓库内建立独立环境，固定依赖的源码版本，询问是否下载 SHARP 研究模型，检查模型摘要、单元测试及镜头库，再生成启动器。请先阅读 [Apple 模型使用条款](https://github.com/apple/ml-sharp/blob/aed6527499ef91cba3b54c18d49a870f25947190/LICENSE_MODEL)。从已有环境运行可使用 `python -m bokeh.launch`。本机路径可在 `.runtime/local.env` 中用每行一个 `键=值` 配置，支持 BOKEH_HOME、BOKEH_LENSES、BOKEH_SHARP_WEIGHTS、BOKEH_ADC、BOKEH_NODE 和 BOKEH_PYTHON。启动日志为运行目录下的 last-session.log。

1. 打开或拖入 JPEG、PNG、WebP 或受支持的 RAW。先核对拍摄时的实际焦距、当前构图的等效焦距和光圈。缺少 EXIF 时界面会提醒，初值偏向手机主摄中央裁切。
2. 若知道原焦点，先点选它，再按“以当前点作为原拍摄焦面”。鼻尖对焦想改到眼睛时，可从鼻尖往远处微调，也可直接点眼睛。近、远按钮每次改变 0.01 屈光度，约 0.65 m 处相当于 4 mm。距离取自单图估计，会有偏差。
3. 展开“输入镜头与口径蚀”可选择拍摄处方、输入可信度和瞳孔截切。只有已知独立拍摄距离且使用通用手机源核时，才启用基于画面边缘的尺度校准。距离未知时保持“从画面估计”。
4. 搜索目标镜头，调整光圈和处方结构。滚轮放大，左右分割比较，按住空格查看原片。预览采用较少的光线和较低的图像分辨率。导出时将重新计算全图。
5. 用 Ctrl+S 导出 JPEG 或 PNG。RAW 输入还可以导出新三通道线性 DNG。原片路径禁止覆盖。

RAW 流程由 [files.py](bokeh/files.py) 调用 Adobe DNG Converter 生成未压缩的 Linear Raw，按相机黑白电平转为线性数据，在相机三通道上渲染，再由 Adobe 重新封装、重建预览。重新读取主图逐点比较量化值，核对方向及关键颜色标签，通过后才提交文件。输出已去马赛克，不能还原成原始 CFA。当前要求可识别的 16 位三通道布局，只验证过有限样机。编辑器的快速色彩预览可能和其他显影器不同。

## 从一次曝光推到另一次曝光

- [SHARP](https://github.com/apple/ml-sharp) 预测椭球。按投影协方差与透射率累积两层可见性、颜色及逆距离。高分辨率可见纹理取自原片，遮挡后方只能估计。
- [镜头传递](bokeh/transport.py) 分开建模拍摄和目标光瞳。源核可以是带口径蚀与半径误差的手机模型，或指定镜头。目标随场点、颜色、焦前焦后变化。默认 35 AA 的常用距离有专门的有限距离追迹。另有通用近似与计算半径上限，界面会显示外推或收窄提示。
- [分层渲染](bokeh/render.py) 先找非负匹配核，并估计同一光瞳位置上遮挡与背景的相关性。孤立亮点另用跨频约束和截白边界。轻微回焦只尝试恢复信息仍可靠的频段。单图丢失的频率、完全饱和的能量和遮住的纹理无法唯一确定。
- [小网络实验](research/policy.py) 以四个光学重渲染结果监督离焦倍率。物件和人像表现不一致，未接入默认成片。全图使用的学习模型是冻结的 SHARP。数学实验中的线性规划、反例和整块否决检查用于离线研究。

固定的 [Lens Bench 版本](https://github.com/anvcor/lens-bench/tree/e680eb120bc1a343a45c5dd838adaca3091b756b) 有 1,009 个镜头条目。通用追迹需在部分处方的画面边缘收窄入射角，不能据此声称已标定每一支实物。镜头库与引擎由 anvcor 发布，见[其许可](https://github.com/anvcor/lens-bench/blob/e680eb120bc1a343a45c5dd838adaca3091b756b/LICENSE)。模型、镜头库、第三方软件、JCam 基包、个人照片及实验权重均不在本仓库。

## 验证

安装完成后在仓库根目录执行 `.\.venv\Scripts\Activate.ps1`，接着运行 [实验说明](docs/experiments.md) 中的命令。单层模拟和边界反例不需要私人照片。私有整图集的重放另需匹配的场景材料和 OpenEXR。桌面和手机的光学求解精度及推理模式不同，测速不能相互替代。
