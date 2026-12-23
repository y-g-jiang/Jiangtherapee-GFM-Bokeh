# Jiangtherapee GFM Bokeh

**给已有散景的照片换镜头。** 一张手机夜景里，路灯已经有了宽度，头发边缘也已经混入背景光。想得到 Leica APO-Summicron-M 35 mm f/2 ASPH.（35 AA）全开的效果，需要知道第一次曝光留下了什么，以及目标镜头会让哪些光线到达同一个像素。

## JGB vs ML-Bokeh

从左到右是 **JGB（本项目）**、**[ML-Bokeh](https://github.com/nandometzger/ml-bokeh)** 和 **模拟 35 AA ƒ/2 参考图**。两边共用同一份 [Apple SHARP](https://github.com/apple/ml-sharp) 高斯和焦面。上排看全图，下排看白框内同一位置。点开图片可按原始像素看局部。

**眼镜与发丝**　看镜框上沿和横过额头的几根细发。JGB 保留了更多独立的发丝和睫毛，ML-Bokeh 里相邻的细线连成了片。

![侧脸与街景。上排为全图，下排为同一只眼睛、镜框和发丝的原尺寸裁切。](docs/comparison/full-validation2.webp)

**前景细绳**　沿着字母 C 上的斜线往下看。ML-Bokeh 里绳子几乎消失了。JGB 保留了交叉关系，但绳子与字母相交处仍有重影。

![细绳穿过 CAFE 字牌。左为 JGB，中为 ML-Bokeh，右为模拟 35 AA。](docs/comparison/fresh-16.webp)

**逆光绒毛与灯斑**　JGB 能分出头顶几缕绒毛。看右侧参考图的黄灯和蓝灯，两种方法都损失了亮度和颜色，JGB 的光斑中心还出现了暗点。

![头顶逆光绒毛和两盏离焦灯。右侧参考图中的光斑更亮，颜色更饱满。](docs/comparison/fiber-full-train2.webp)

[浏览全部 13 组对比图](docs/comparison/README.md) · [两边都失焦的围栏](docs/comparison/test-11.webp) · [对照设置与逐图数据](docs/ml-bokeh.md)

## 两种方法如何改变景深

| | ML-Bokeh | GFM Bokeh |
|---|---|---|
| 画面细节从哪里来 | 每个视点都从三维高斯重新渲染 | 可见细节优先沿用原片，高斯提供前后层、覆盖率和被遮挡区域的线索 |
| 怎么改变光圈 | 在圆形光瞳上移动虚拟相机，对齐焦面后平均 | 同时估计拍摄镜头和目标镜头的点扩散函数，计算已有光斑还应怎样变化 |
| 怎么处理轮廓 | 每个视点独立判断三维可见性，能表达多层遮挡 | 对同一条光线联合计算前景遮挡与背景亮度，在两层内分配原片的光 |
| 适合研究的问题 | 多视点、连续移焦、复杂遮挡 | 保持原构图和纹理，模拟具体镜头的场边光斑、色边与焦前焦后差异 |

## 同一份高斯，两种渲染结果

13 个模拟场景各预测一次。两边共用拍摄图、焦点、模拟对焦距离和三维尺度。ML-Bokeh 每图积分 512 个视点。主对照还为它匹配了弥散量、主点和输出取整方式。目标是同一场景独立渲染的 35 AA 画面。全图按线性 RGB 计算 PSNR，按图等权平均，单位为 dB，越高越好。

| 场景 | 保留输入 | ML-Bokeh 对齐后 | GFM | GFM 相对 ML-Bokeh |
|---|---:|---:|---:|---:|
| 5 张人像 | 32.04 | 33.82 | **36.04** | +2.23 |
| 8 张物件 | **30.88** | 27.34 | 29.18 | +1.84 |
| 13 张合计 | 31.33 | 29.83 | **31.82** | **+1.99** |

![每张图相对 ML-Bokeh 和保留输入的 PSNR 差值。13 张均高于对齐后的 ML-Bokeh，4 张低于输入，其中高反差围栏低 10.49 dB。](docs/ml-bokeh-deltas.svg)

**侧脸与街景**比对齐后的 ML-Bokeh 高 5.47 dB，**逆光绒毛与灯串**只高 0.76 dB。全图分数无法证明耳廓、细发或透明物体已经处理好。更严格的自检是和保留输入比较。GFM 有 9 张改善，另 4 张退步。高反差围栏从输入的 30.67 dB 降到 20.17 dB，是最明显的失败。

这些是参与过开发的模拟图。目标镜头已知，且与 GFM 的镜头模型有关。结果不能外推到真机盲测，也不能分离原片纹理、镜头处方和遮挡算法各自贡献的分数。[逐图数据、四种 ML-Bokeh 对照与误差分析](docs/ml-bokeh.md) · [统计原表](docs/ml-bokeh-benchmark.json) · [评测代码](research/compare_mlbokeh.py)

## 为什么已经虚的灯容易越做越软

设场景点和焦面的距离分别为 $z,z_f$。在[平移相机并补偿主点的模型](https://github.com/nandometzger/ml-bokeh/blob/b0e6f6b6f3b0210840dce6c883fb7eb5dc215940/src/sharp/utils/bokeh_renderer.py#L185-L278)里，光瞳上的位移 $\mathbf u$ 引起像点平移

$$
\Delta\mathbf x = f_{\rm px}\,\mathbf u\left(\frac{1}{z_f}-\frac{1}{z}\right).
$$

焦面上的像点保持不动。离焦点随光瞳位置展开。对一个已经离焦的局部平面，设清晰辐亮度为 $x$，拍摄和目标点扩散函数分别为 $p_s,p_t$，观测为 $y$。忽略噪声和遮挡时，

$$
y=p_s*x,\qquad y_t=p_t*x,\qquad p_t*y=(p_t*p_s)*x.
$$

以均匀圆盘为例，半径 $r$ 在任一轴上的方差为 $r^2/4$。从 ƒ/4 换到 ƒ/2，理想半径由 $r$ 变为 $2r$。直接在输入上叠加目标圆盘，标准差会达到目标的 $\sqrt{5}/2$ 倍，**多出 11.8%**。这个例子说明重复卷积的代价。ML-Bokeh 会重建场景，不能用这个数字代替它的实测误差。

### 从一个拍摄光斑变成另一个光斑

只补足方差给出的半径是 $\sqrt{r_t^2-r_s^2}$。这能约束光斑的宽度，无法同时保证边缘、猫眼形状和内部亮度。GFM 在不同视场、颜色与物距上分别求核。设 $\mathcal P_s$ 是一组可能的拍摄核，$h$ 是要施加的变化。局部目标为

$$
\min_{h\geq 0,\ \sum_i h_i=1}\quad
\max_{p\in\mathcal P_s}\ \frac12\big\|p*h-p_t\big\|_1 .
$$

这个量有直接的亮度意义。若场景满足 $0\leq x\leq M$，两核相减后总和为零，正负质量各等于一半的绝对值和。因此任何一个像素的误差都不超过 $M\|p*h-p_t\|_1/2$。界限限于给定的核、单层和线性成像假设。[近似求解器](bokeh/fast.py)把候选投影到非负、和为一的集合，计算完整卷积尾部，仅在最坏误差下降时替换初值。

对于线性 RAW，远层散景需要扩大时，[另一条路径](bokeh/lights.py)在重叠区域内先估计非负辐亮度，再通过目标镜头积分。灯、文字和反光共用这一计算。上表使用 8 位 RGB，**没有测量 RAW 恢复或 JTL 显影的收益**。

### 为什么发丝旁边会多一圈亮边

同一条光线上的前景覆盖率记作 $\alpha$，后方辐亮度为 $B$。对光瞳取平均，能穿过前景的背景光是

$$
\mathbb E[(1-\alpha)B]=(1-\mathbb E[\alpha])\,\mathbb E[B]-\operatorname{Cov}(\alpha,B).
$$

如果前景恰好挡住最亮的那些光线，协方差为正。把背景和遮罩分开模糊再相乘，就会放进过多背景光。GFM 在[同一光瞳位置采样两层](bokeh/visibility.py)，[分配原片颜色](bokeh/plates.py)时计入拍摄协方差，[合成](bokeh/render.py)时再减去目标协方差。两次曝光的可见性可以不同。

两层近似仍可能把细绳、透明边缘和远景压到同一层。原片已经丢失的频率、完全截白的光源能量和被彻底遮住的纹理也无法由单张照片唯一确定。[可辨识性与反例](docs/inference.md) · [RAW 传递与失败样例](docs/raw-transfer.md) · [早期消融](docs/experiments.md)

---

[镜头处方与追迹引擎](https://github.com/anvcor/lens-bench/tree/e680eb120bc1a343a45c5dd838adaca3091b756b)由 anvcor 发布，固定版本含 1,009 个镜头条目。默认 35 AA 在适用范围内使用有限距离追迹，其他处方或距离可能需要近似、外推或收窄入射角。条目数不代表逐支实物标定。参见 [Lens Bench 许可](https://github.com/anvcor/lens-bench/blob/e680eb120bc1a343a45c5dd838adaca3091b756b/LICENSE)和 [SHARP 模型条款](https://github.com/apple/ml-sharp/blob/aed6527499ef91cba3b54c18d49a870f25947190/LICENSE_MODEL)。模型权重、镜头库、第三方软件和个人照片均单独存放。

[桌面版](docs/desktop.md) · [JTL 显影链路](docs/jtl.md) · [JCam 实验版](docs/mobile.md)
