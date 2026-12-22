# Jiangtherapee-GFM-Bokeh

**Jiangtherapee Bokeh Lab** 是一个从单张照片换光圈、模拟镜头和轻微移焦的研究项目。可以直接输入已有明显散景的照片。默认目标为 Leica APO-Summicron-M 35 mm f/2 ASPH.（35 AA）全开，保留原构图。切换目标镜头改变的是光学响应，不会自动裁切或更换透视。

[JTL 显影链路](docs/jtl.md) · [数学推导](docs/inference.md) · [模拟、失败样例和小网络对照](docs/experiments.md) · [JCam 实验版构建](docs/mobile.md)

**当前限制**　人物轮廓与远景交界处仍可能有明显的抠像感，尤其是逆光耳廓、细发和紧邻强光的边缘。请在全尺寸下核对这些区域。Large 需要另外配置推理程序和权重，默认安装提供 SHARP。

## 在 Windows 上使用

准备 64 位 Python 3.10 或 3.11（含 py 启动器）、Git、Node.js 和支持 CUDA 12.4 的 NVIDIA 显卡驱动。RAW 另需本机安装 Adobe DNG Converter。CPU 模式可通过 `setup.cmd -CPU` 选择，未经完整耗时评估。

~~~powershell
git clone https://github.com/y-g-jiang/Jiangtherapee-GFM-Bokeh.git
cd Jiangtherapee-GFM-Bokeh
.\setup.cmd
.\Jiangtherapee-Bokeh-Lab.exe
~~~

安装脚本在仓库内建立独立环境，固定依赖的源码版本，询问是否下载 SHARP 研究模型，首次安装会获取[配套的 JTL 1.3.5 源码](https://github.com/y-g-jiang/Jiangtherapee-To-Leica/tree/f9db5d066d2b7682747abec02a80e1a6479c7d33)（可用 `-JtlSource` 指定已有副本），缺失的显影权重沿用 1.3.4 便携包，检查模型摘要、单元测试及镜头库，再生成启动器。请先阅读 [Apple 模型使用条款](https://github.com/apple/ml-sharp/blob/aed6527499ef91cba3b54c18d49a870f25947190/LICENSE_MODEL)。从已有环境运行可使用 `python -m bokeh.launch`。本机路径可在 `.runtime/local.env` 中用每行一个 `键=值` 配置，支持 BOKEH_HOME、BOKEH_LENSES、BOKEH_SHARP_WEIGHTS、BOKEH_ADC、BOKEH_NODE、BOKEH_PYTHON、BOKEH_JTL 和 BOKEH_JTL_DEPS。启动日志为运行目录下的 last-session.log。

1. 打开或拖入 JPEG、PNG、WebP 或受支持的 RAW。首次加载 SHARP 时会显示阶段和已用时间，顺序读权重时还显示进度及速度。先核对拍摄时的实际焦距、当前构图的等效焦距和光圈。缺少 EXIF 时界面会提醒，初值偏向手机主摄中央裁切。
2. 若知道原焦点，先点选它，再按“以当前点作为原拍摄焦面”。鼻尖对焦想改到眼睛时，可从鼻尖往远处微调，也可直接点眼睛。近、远按钮每次改变 0.01 屈光度，约 0.65 m 处相当于 4 mm。距离取自单图估计，会有偏差。
3. 展开“输入镜头与口径蚀”可选择拍摄处方、输入可信度和瞳孔截切。只有已知独立拍摄距离且使用通用手机源核时，才启用基于画面边缘的尺度校准。距离未知时保持“从画面估计”。
4. 搜索目标镜头，调整光圈和处方结构。滚轮放大，左右分割比较，按住空格查看原片。预览采用较少的光线和较低的图像分辨率。导出时将重新计算全图。
5. 右栏「JTL 显影」默认 M9，可切换 M10-R、徕卡生动或仅光学。高光压缩默认为 50%，重置时也回到 50%。各百分比都可以拖动滑杆或输入数字，按 1% 同步。M9 和 M10-R 的局部重打光降至 0% 时仍保留相机显影。左右对比始终使用同一显影设置和原片测光，观察虚化前后的变化。
6. 用 Ctrl+S 保存。默认只导出全尺寸 JPEG，质量为 90，采用 4:4:4 色度采样。可在右栏「导出格式」处切换格式，用滑杆或数字框设置 JPEG 质量（1–100）。启用 JTL 时还可选 16 位 TIFF 或 16 位 PNG，以上均嵌入 sRGB。仅光学模式支持 JPEG 和 PNG。RAW 原构图还可另存三通道线性 DNG，只含光学结果，供独立显影。原片路径禁止覆盖。

RAW 流程由 [files.py](bokeh/files.py) 调用 Adobe DNG Converter 生成未压缩的 Linear Raw，按相机黑白电平转为线性数据，在相机三通道上渲染。色彩优先使用原始 RAW 中的相机矩阵，其次读取转换件中的 Embedded 原机配置，最后回退到 ADC 矩阵。窗口右下角显示本张照片所用的来源。JTL 直接接收浮点图像。仅在导出 DNG 时由 Adobe 重新封装、重建预览，重新读取主图逐点比较量化值，核对方向及关键颜色标签，通过后才提交文件。输出已去马赛克，不能还原成原始 CFA。当前要求可识别的 16 位三通道布局，只验证过有限样机。编辑器的快速色彩预览可能和其他显影器不同。

## 从一次曝光推到另一次曝光

- [SHARP](https://github.com/apple/ml-sharp) 预测椭球。[局部分层](bokeh/scene.py) 按深度顺序投影，在轮廓两侧寻找有支撑的深度间隙，再逐像素累积前后两层。高分辨率可见纹理取自原片，遮挡后方只能估计。
- [镜头传递](bokeh/transport.py) 分开建模拍摄和目标光瞳。源核可以是带口径蚀与半径误差的手机模型，或指定镜头。目标随场点、颜色、焦前焦后变化。默认 35 AA 的常用距离有专门的有限距离追迹。另有通用近似与计算半径上限，界面会显示外推或收窄提示。
- [分层渲染](bokeh/render.py) 估计同一光瞳位置上遮挡与背景的相关性。RAW 先在相机通道估计截白处的颜色。在远层散景扩大的区域，按相同的光学模型反推局部非负辐亮度，再用目标镜头成像。近层和已显影照片仍用相对传递核。桌面出图不检测或计数灯芯。预览与全图统一按输入分辨率限制可恢复的模糊半径。轻微回焦通过[局部光学求解](bokeh/refocus.py)恢复纹理，剔除跨越饱和与遮挡区域的滤波支撑，并约束亮度不超出邻域范围。已严重失焦的区域保留原有模糊。
- [RAW 方法与对照](docs/raw-transfer.md) 说明当前实验实现的假设与退步样例。单图无法唯一确定丢失的频率、完全饱和的能量和被遮挡的纹理。
- [小网络实验](research/policy.py) 以四个光学重渲染结果监督离焦倍率。物件和人像表现不一致，未接入默认成片。几何使用冻结的 SHARP。显影可选 JTL 的局部重打光或徕卡生动模型。数学实验中的线性规划、反例和整块否决检查用于离线研究。

固定的 [Lens Bench 版本](https://github.com/anvcor/lens-bench/tree/e680eb120bc1a343a45c5dd838adaca3091b756b) 有 1,009 个镜头条目。通用追迹需在部分处方的画面边缘收窄入射角，不能据此声称已标定每一支实物。镜头库与引擎由 anvcor 发布，见[其许可](https://github.com/anvcor/lens-bench/blob/e680eb120bc1a343a45c5dd838adaca3091b756b/LICENSE)。模型、镜头库、第三方软件、JCam 基包、个人照片及实验权重均不在本仓库。

## 验证

安装完成后在仓库根目录执行 `.\.venv\Scripts\Activate.ps1`，接着运行 [实验说明](docs/experiments.md) 中的命令。单层模拟和边界反例不需要私人照片。私有整图集的重放另需匹配的场景材料和 OpenEXR。桌面和手机的光学求解精度及推理模式不同，测速不能相互替代。
