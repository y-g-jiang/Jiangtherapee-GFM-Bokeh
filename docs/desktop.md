# Bokeh Lab 桌面版

准备 64 位 Python 3.10 或 3.11（含 py 启动器）、Git、Node.js 和支持 CUDA 12.4 的 NVIDIA 显卡驱动。RAW 另需本机安装 Adobe DNG Converter。CPU 模式可通过 `setup.cmd -CPU` 选择，未经完整耗时评估。

~~~powershell
git clone https://github.com/y-g-jiang/Jiangtherapee-GFM-Bokeh.git
cd Jiangtherapee-GFM-Bokeh
.\setup.cmd
.\Jiangtherapee-Bokeh-Lab.exe
~~~

安装脚本在仓库内建立独立环境，固定依赖的源码版本，询问是否下载 SHARP 研究模型，首次安装或升级旧的托管版本时会获取[配套的 JTL 1.3.5 源码](https://github.com/y-g-jiang/Jiangtherapee-To-Leica/tree/e0aaffcd57c8f0c6c79bce2bf37825531e4b49cb)（可用 `-JtlSource` 指定已有副本），缺失的显影权重沿用 1.3.4 便携包，检查模型摘要、单元测试及镜头库，再生成启动器。请先阅读 [Apple 模型使用条款](https://github.com/apple/ml-sharp/blob/aed6527499ef91cba3b54c18d49a870f25947190/LICENSE_MODEL)。从已有环境运行可使用 `python -m bokeh.launch`。本机路径可在 `.runtime/local.env` 中用每行一个 `键=值` 配置，支持 BOKEH_HOME、BOKEH_LENSES、BOKEH_SHARP_WEIGHTS、BOKEH_ADC、BOKEH_NODE、BOKEH_PYTHON、BOKEH_JTL 和 BOKEH_JTL_DEPS。启动日志为运行目录下的 last-session.log。

如果此前使用安装脚本下载的配套版本，再次运行 setup.cmd 会更新处于旧提交且无本地改动的分离检出。自选的 JTL 目录请使用上述配套版本。JGB 的 M9 使用 KAF-18500 原厂典型响应，保留成片暗角补偿，支持从径向补偿前的 DNG 计算白平衡。详见[显影链路](jtl.md)。

1. 打开或拖入 JPEG、PNG、WebP 或受支持的 RAW。首次加载 SHARP 时会显示阶段和已用时间，顺序读权重时还显示进度及速度。先核对拍摄时的实际焦距、当前构图的等效焦距和光圈。缺少 EXIF 时界面会提醒，初值偏向手机主摄中央裁切。
2. 若知道原焦点，先点选它，再按“以当前点作为原拍摄焦面”。鼻尖对焦想改到眼睛时，可从鼻尖往远处微调，也可直接点眼睛。近、远按钮每次改变 0.01 屈光度，约 0.65 m 处相当于 4 mm。距离取自单图估计，会有偏差。
3. 展开“输入镜头与口径蚀”可选择拍摄处方、输入可信度和瞳孔截切。只有已知独立拍摄距离且使用通用手机源核时，才启用基于画面边缘的尺度校准。距离未知时保持“从画面估计”。
4. 搜索目标镜头，调整光圈和处方结构。滚轮放大，左右分割比较，按住空格查看原片。预览采用较少的光线和较低的图像分辨率。导出时将重新计算全图。
5. 右栏「JTL 显影」默认 M9，可切换 M10-R、徕卡生动或仅光学。高光压缩默认为 50%，重置时也回到 50%。各百分比都可以拖动滑杆或输入数字，按 1% 同步。M9 和 M10-R 的局部重打光降至 0% 时仍保留相机显影。左右对比始终使用同一显影设置和原片测光，观察虚化前后的变化。
6. 用 Ctrl+S 保存。默认只导出全尺寸 JPEG，质量为 90，采用 4:4:4 色度采样。可在右栏「导出格式」处切换格式，用滑杆或数字框设置 JPEG 质量（1–100）。启用 JTL 时还可选 16 位 TIFF 或 16 位 PNG，以上均嵌入 sRGB。仅光学模式支持 JPEG 和 PNG。RAW 原构图还可另存三通道线性 DNG，只含光学结果，供独立显影。原片路径禁止覆盖。

RAW 流程由 [files.py](../bokeh/files.py) 调用 Adobe DNG Converter 生成未压缩的 Linear Raw，按相机黑白电平转为线性数据，在相机三通道上渲染。色彩优先使用原始 RAW 中的相机矩阵，其次读取转换件中的 Embedded 原机配置，最后回退到 ADC 矩阵。窗口右下角显示本张照片所用的来源。JTL 直接接收浮点图像。仅在导出 DNG 时由 Adobe 重新封装、重建预览，重新读取主图逐点比较量化值，核对方向及关键颜色标签，通过后才提交文件。输出已去马赛克，不能还原成原始 CFA。当前要求可识别的 16 位三通道布局，只验证过有限样机。编辑器的快速色彩预览可能和其他显影器不同。

## 验证

安装完成后在仓库根目录执行 `.\.venv\Scripts\Activate.ps1`，接着运行 [实验说明](experiments.md) 中的命令。单层模拟和边界反例不需要私人照片。私有整图集的重放另需匹配的场景材料和 OpenEXR。桌面和手机的光学求解精度及推理模式不同，测速不能相互替代。

## 镜头和模型来源

[Lens Bench 的处方与追迹引擎](https://github.com/anvcor/lens-bench/tree/e680eb120bc1a343a45c5dd838adaca3091b756b)由 anvcor 发布。固定版本含 1,009 个镜头条目。默认 35 AA 在适用范围内使用有限距离追迹，其他处方或距离可能需要近似、外推或收窄入射角。条目数不代表逐支实物标定。参见 [Lens Bench 许可](https://github.com/anvcor/lens-bench/blob/e680eb120bc1a343a45c5dd838adaca3091b756b/LICENSE)和 [SHARP 模型条款](https://github.com/apple/ml-sharp/blob/aed6527499ef91cba3b54c18d49a870f25947190/LICENSE_MODEL)。

[JTL 显影链路](jtl.md) · [JCam 实验版](mobile.md)
