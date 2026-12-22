# JCam 景深实验室

面向自有 JCam 11.3 beta、versionCode 82 的独立实验构建。目标包名 com.jcam.camera.gfmt，版本 11.4（83），桌面名称 JCam GFM1。只添加相册入口及编辑器，不替换原相机。构建器要求匹配的清单、GalleryActivity 和布局调用，遇到基版差异会停止。每次本地签名用临时测试身份，构建结束删除测试私钥。不同构建不保证能互相覆盖安装。

## 编辑

从相册的 JTL 显影旁打开“景深实验室”，先导入同一次构建生成的 GFM-SHARP.zip。校验清单中的 18 份模型、文件长度和 SHA-256，准备本地推理缓存。输入支持 JPEG、PNG、WebP，限制为 2,000 万像素。可修正实际焦距、等效焦距、光圈和光瞳截切，搜索镜头、拖动光圈、点按移焦、每次前后移动 0.01 D。长按中间的距离按钮设置原焦面，短按复位。按住对比检查原片。保存副本输出到 Pictures/JCam，质量 97 的 JPEG。RAW 与三通道 DNG 由 Windows 版处理。

## 光学与推理

- 由 [Java 编辑器](../mobile/src/GfmEditor.java) 发起独立的 ARM64 推理进程。照片先统一送入 1536 输入缓冲，快速 512、768 两档只取五个局部与全局块，完整档取 35 个块。快速档改变了 SHARP 的采样和解码分辨率。输出为两层的投影几何与可见性，不需要在每次换焦时重跑主干。
- [推理](../mobile/native/sharp.hpp) 将两个编码器按块导出，对匹配的 SM8650、SM8850 尝试 QNN HTP，部分计算保留 CPU。加速子图明确禁用隐式 CPU 回退。缓存载入失败会删除失效缓存重建。其他芯片采用 CPU 配置，未实测性能与兼容性。
- [渲染](../mobile/native/optics.hpp) 在各层分别预乘覆盖率，按弥散圆选择多分辨率采样。[默认 35 AA](../mobile/finite.py) 预计算 9 个对焦位置、8 档光圈、13 个场点，每点 384 条绿光射线。保留对焦残差和逆距离斜率。其他镜头使用简化的三场点表，构建中有 25 支需要收窄外场。输入侧按截切光瞳的一二阶矩补偿，有限采样再修正中心和尺度。
- 手机为简化算法。缺少桌面完整的 RGB 求解、跨频与截白联合约束。小幅移焦使用有界近似，角落光斑仍可能有采样纹理。

## 本地构建

需要自己的 JCam 11.3 APK、Windows JDK、Android SDK（含平台 android.jar、构建工具和 d8）、NDK r29、Apktool 及对应的运行库。验证环境使用 com.microsoft.onnxruntime:onnxruntime-android-qnn:1.24.3 的头文件和 arm64-v8a 库，另配套 QNN HTP 的 V75、V81 stub 与 skel。将相应文件放在同一解包目录下的 headers 和 jni/arm64-v8a。使用与桌面相同的 SHARP 和 Lens Bench 版本。只在具有上述材料的本地研究环境运行。下方变量由构建者指定，JdkBin 指向 java.exe 所在目录。

~~~powershell
.\.venv\Scripts\Activate.ps1
python -m pip install onnx
python mobile/export.py
python mobile/export.py tail
python mobile/export.py fast
python mobile/export.py quick
python mobile/profiles.py
python mobile/finite.py
python mobile/pack.py
$bundle = (Resolve-Path .runtime/mobile).Path
python mobile/build_native.py --ndk $Ndk --ort $Runtime --bundle $bundle
python mobile/integrate.py --apk $BaseApk --work .runtime/build114 --jdk $JdkBin --platform $AndroidJar --tools $BuildTools --apktool $ApktoolJar --bundle $bundle --rt "$Runtime/jni/arm64-v8a"
~~~

如已单独设置 BOKEH_HOME，bundle 应改为该目录下的 mobile。选择新的空工作目录，保留生成的 APK 和配对的模型包。模型包约 3 GB，导入和推理还要占用额外空间。

## 验证范围

小米 14 离线合成数据，快速 512，分别测量几何预测和 4096×3072 光学渲染。首次几何含编译 48.575 秒，复用缓存 12.046 秒。光学渲染 1.136 秒，960 长边预览 0.131 秒。缓存后两项合计约 13.18 秒。各项输入使用不同的合成图，不含解码、进程外读写和 JPEG 编码，不能当作一次相册操作总时间。

本地检查了签名、ZIP 对齐、DEX 入口及资源。在设备上通过 [OfflineCheck](../mobile/src/OfflineCheck.java) 加载打包后的代码，以替代宿主离屏验证编辑入口和 JNI 移焦。该检查不覆盖真实相册导航、模型文档选择器、应用权限、安装及相册写入。其他机型尚未验证。
