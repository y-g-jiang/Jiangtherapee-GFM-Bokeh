"""Jiangtherapee Bokeh Lab · Qt desktop editor."""
import math, os, sys, time
from pathlib import Path
if sys.version_info<(3,11):
    # PySide's typing compatibility layer changes typing.Self in Python 3.10.
    import torch._dynamo
from PySide6.QtCore import Qt, QTimer,QRectF, QPointF, Signal, QObject, QThreadPool, QRunnable, QSize, QSignalBlocker
from PySide6.QtGui import (QColor,QFont,QIcon,QImage,QPainter,QPainterPath,QPen,QPixmap,
                           QShortcut,QKeySequence,QLinearGradient,QRadialGradient)
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QFrame,QLabel,QPushButton,QHBoxLayout,
    QVBoxLayout,QFileDialog,QComboBox,QSlider,QDoubleSpinBox,QSizePolicy,QScrollArea,QProgressBar,
    QMessageBox,QLineEdit,QCompleter,QCheckBox)
import numpy as np
from .files import DEFAULT_JPEG_QUALITY,load,RAWS,JPEGS
from .optics import Settings,catalog,prescription
from .finish import Pipeline, rgb8, save_codes
from . import large35
from . import jtl
from .config import HOME, DEFAULT_LENS
from .scene import build

BG='#121517'
ACCENT='#c9ee91'
MUTED='#989fa3'
QSS="""
* {font-family:"Microsoft YaHei UI","Segoe UI";font-size:13px;color:#e8ebec;outline:none}
QMainWindow,QWidget#shell {background:#141719}
QFrame#top {background:#1a1e20;border-bottom:1px solid #2c3032}
QFrame#bottom {background:#1a1e20;border-top:1px solid #2c3032}
QWidget#side,QScrollArea {background:#1c2022;border:none}
QLabel#sub {color:#9ca5aa;font-size:12px}
QLabel#heading {font-size:13px;color:#eef2f2;font-weight:600}
QLabel#metric {font-family:"Consolas";font-size:19px;color:#d6efa9}
QLabel#brand {font:600 16px "Segoe UI";letter-spacing:.15px}
QLabel#tag {color:#c9ee91;background:#30382a;padding:4px 7px;border-radius:5px;font-size:11px}
QFrame#line{background:#34383b;max-height:1px;min-height:1px}
QPushButton,QComboBox,QLineEdit,QDoubleSpinBox{border:1px solid #373d40;background:#282d30; border-radius:7px;padding:7px 12px;min-height:18px;}
QDoubleSpinBox{padding:6px 3px 6px 8px;}
QComboBox{padding:8px 20px 8px 10px}
QComboBox::drop-down{border:none;width:20px}
QComboBox::down-arrow{image:none;border:1px solid #a2a9ab;width:4px;height:4px;border-radius:2px;background:#a2a9ab}
QComboBox QAbstractItemView,QAbstractItemView{background:#252a2d;color:#edf1f2;border:1px solid #474f53;selection-background-color:#45553b;selection-color:#fff;padding:5px}
QAbstractItemView::item{min-height:28px}
QPushButton:hover,QComboBox:hover,QDoubleSpinBox:hover,QLineEdit:focus{background:#33393c;border-color:#51595b}
QPushButton:pressed,QPushButton:checked{background:#38452f;border-color:#748d57;color:#d7f7a6}
QPushButton#primary {background:#c9ee91;color:#182012;border:1px solid #c9ee91;font-weight:600;padding:7px 19px}
QPushButton#primary:hover {background:#dcf7b4}
QPushButton#quiet {border:none;background:transparent;color:#bac3c7}
QPushButton#quiet:hover {color:#fff;background:#2a3033}
QPushButton:disabled,QPushButton#primary:disabled,QDoubleSpinBox:disabled{background:#25292b;border-color:#2f3335;color:#788084}
QSlider::groove:horizontal{height:3px;border-radius:1px;background:#40474a}
QSlider::sub-page:horizontal{background:#beda92;border-radius:1px}
QSlider::handle:horizontal{width:14px;height:14px;background:#e1f7bf;border-radius:7px;margin:-6px 0}
QSlider{min-height:25px}
QProgressBar{background:#2a3134;border-radius:2px;max-height:3px}
QProgressBar::chunk{background:#bfe68d}
QScrollBar:vertical{background:#1c2022;width:6px}
QScrollBar::handle:vertical{background:#434a4c;border-radius:3px}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical{height:0}
QToolTip{color:#f4f4f4;background:#303638;border:1px solid #586365;padding:5px}
"""
def label(t='',style=''):
    x=QLabel(t)
    x.setObjectName(style)
    return x
def button(text,callback=None,kind='',tip=''):
    x=QPushButton(text)
    x.setObjectName(kind)
    x.setCursor(Qt.PointingHandCursor)
    if callback:x.clicked.connect(callback)
    if tip:x.setToolTip(tip)
    return x
def layout(parent=None,row=False,margin=0,gap=8):
    q=(QHBoxLayout if row else QVBoxLayout)(parent)
    q.setContentsMargins(margin,margin,margin,margin);q.setSpacing(gap)
    return q
def row(box,*items):
    q=layout(row=True)
    for x in items:
        if x is None:q.addStretch()
        else:q.addWidget(x)
    box.addLayout(q)
    return q
def spin(low,high,value,step=.1,dec=2):
    b=QDoubleSpinBox();b.setRange(low,high);b.setSingleStep(step);b.setDecimals(dec)
    b.setButtonSymbols(QDoubleSpinBox.NoButtons)
    b.setValue(value);b.setKeyboardTracking(False)
    b.setAlignment(Qt.AlignCenter)
    return b
def percent_row(box,title,value,maximum=100,minimum=0):
    caption=label(title)
    caption.setMinimumWidth(92)
    slider=QSlider(Qt.Horizontal)
    slider.setRange(minimum,maximum)
    slider.setValue(value)
    number=spin(minimum,maximum,value,1,0)
    number.setFixedWidth(76)
    number.setSuffix('%')
    for widget in (slider,number):widget.setAccessibleName(title)
    slider.valueChanged.connect(number.setValue)
    number.valueChanged.connect(lambda v:slider.setValue(round(v)))
    row(box,caption,slider,number)
    return caption,slider,number

def pix(rgb):
    y=np.ascontiguousarray(rgb)
    return QPixmap.fromImage(QImage(y.data,y.shape[1],y.shape[0],y.strides[0],QImage.Format_RGB888).copy())

def logo():
    icon=QPixmap(96,96);icon.fill(Qt.transparent)
    p=QPainter(icon);p.setRenderHint(QPainter.Antialiasing);p.translate(48,48)
    p.setPen(QPen(QColor(ACCENT),5.5,Qt.SolidLine,Qt.RoundCap))
    for _ in range(6):
        p.drawLine(QPointF(0,-39),QPointF(24,1));p.rotate(60)
    p.end()
    return icon

class Canvas(QWidget):
    focus=Signal(float,float)
    open=Signal()
    zoomed=Signal(str)
    def __init__(self):
        super().__init__()
        self.source=self.after=None
        self.zoom=1.;self.pan=QPointF();self.down=None
        self.preview=False;self.compare=False;self.split=.33;self.point=None;self.matched=None
        self.setMouseTracking(True)
        self.setMinimumSize(240,260)
        self.setCursor(Qt.CrossCursor)
    def fit(self):
        self.zoom=1.;self.pan=QPointF()
        self.update()
    def rect_img(self):
        w,h=self.source.width(),self.source.height()
        k=min((self.width()-64)/w,(self.height()-54)/h)*self.zoom
        return QRectF((self.width()-w*k)*.5+self.pan.x(),(self.height()-h*k)*.5+self.pan.y(),w*k,h*k)
    def paintEvent(self,e):
        p=QPainter(self);p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(),QColor('#101315'))
        if not self.source:
            p.translate(self.width()/2,self.height()/2)
            p.setPen(Qt.NoPen)
            for x,y,r,h in [(-36,-54,54,'#729759'),(40,-63,42,'#3f7064'),(-5,-100,42,'#927341')]:
                g=QRadialGradient(x,y,r)
                g.setColorAt(0,QColor(h));g.setColorAt(.92,QColor(h));g.setColorAt(1,QColor('#101315'))
                p.setOpacity(.48);p.setBrush(g);p.drawEllipse(QPointF(x,y),r,r)
            p.setOpacity(1)
            p.setFont(QFont('Microsoft YaHei UI',16,QFont.DemiBold));p.setPen(QColor('#e6ebea'))
            p.drawText(QRectF(-230,30,460,38),Qt.AlignCenter,'拖入照片，开始调整景深')
            p.setFont(QFont('Segoe UI',10));p.setPen(QColor(MUTED))
            p.drawText(QRectF(-250,77,500,25),Qt.AlignCenter,'JPEG    /    PNG    /    DNG    /    CAMERA RAW')
        else:
            r=self.rect_img()
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            def draw(img):
                p.drawPixmap(r,img,QRectF(img.rect()))
            draw(self.source if self.preview or not self.after else self.after)
            if self.compare and not self.preview and self.after:
                x=r.left()+self.split*r.width()
                p.save();p.setClipRect(QRectF(r.left(),r.top(),self.split*r.width(),r.height()));draw(self.matched if self.matched else self.source);p.restore()
                p.setPen(QPen(QColor('#efefeb'),1.3));p.drawLine(QPointF(x,r.top()),QPointF(x,r.bottom()))
                p.setBrush(QColor('#1f2627'));p.drawEllipse(QPointF(x,r.center().y()),16,16)
                p.drawText(QRectF(x-15,r.center().y()-15,30,30),Qt.AlignCenter,'‹  ›')
                for j,t in enumerate(('未虚化' if self.matched else '原片','成片')):
                    a=QRectF(r.left()+12 if not j else r.right()-69,r.top()+12,56,26)
                    p.setPen(Qt.NoPen);p.setBrush(QColor(20,23,24,190));p.drawRoundedRect(a,5,5)
                    p.setPen(QColor('#f3f4f2'));p.drawText(a,Qt.AlignCenter,t)
            if self.point and not self.preview:
                x,y=self.point
                p.translate(r.left()+x*r.width(),r.top()+y*r.height())
                p.setBrush(Qt.NoBrush)
                for c,width in [('#99000000',3.2),(ACCENT,1.6)]:
                    p.setPen(QPen(QColor(c),width))
                    for _ in range(4):
                        p.drawLine(-17,-9,-17,-17);p.drawLine(-17,-17,-9,-17);p.rotate(90)
                    p.drawEllipse(QPointF(),2,2)
        p.end()
    def scale(self,new,center):
        if not self.source:return
        z=max(1,min(10,new));c=QPointF(self.width()/2,self.height()/2)
        self.pan=center-c-(center-c-self.pan)*(z/self.zoom)
        if z==1:self.pan=QPointF()
        self.zoom=z;self.zoomed.emit(f'{z:.1f}×');self.update()
    def wheelEvent(self,e):
        self.scale(self.zoom*1.18**(e.angleDelta().y()/120),e.position())
    def mousePressEvent(self,e):
        if not self.source:self.open.emit();return
        self.down=e.position();self.base=self.pan
        r=self.rect_img()
        self.slide=self.compare and abs(self.down.x()-r.left()-self.split*r.width())<21
    def mouseMoveEvent(self,e):
        if self.down is None:return
        if self.slide:
            r=self.rect_img();self.split=np.clip((e.position().x()-r.left())/r.width(),0,1)
        elif self.zoom>1:
            self.pan=self.base+e.position()-self.down
        self.update()
    def mouseReleaseEvent(self,e):
        if self.down is not None and not self.slide and (self.down-e.position()).manhattanLength()<5:
            r=self.rect_img()
            if r.contains(e.position()):
                self.focus.emit((e.position().x()-r.x())/r.width(),(e.position().y()-r.y())/r.height())
        self.down=None
    def mouseDoubleClickEvent(self,e):
        self.scale(2 if self.zoom==1 else 1,e.position())

class Events(QObject):
    done=Signal(object)
    error=Signal(str)
    status=Signal(str)
class Job(QRunnable):
    def __init__(self,fn):
        super().__init__();self.fn=fn;self.events=Events()
    def run(self):
        try:self.events.done.emit(self.fn(self.events.status.emit))
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.events.error.emit(str(e) or type(e).__name__)
class Editor(QMainWindow):
    def __init__(self):
        super().__init__();self.setWindowTitle('Jiangtherapee Bokeh Lab')
        self.resize(1400,910);self.setMinimumSize(955,650)
        self.setWindowIcon(QIcon(logo()));self.setAcceptDrops(True)
        self.pool=QThreadPool(self);self.pool.setMaxThreadCount(1)
        self.fullPhoto=self.large=self.largeCodes=None
        self.photo=self.scene=self.pipeline=None;self.lock=False;self.revision=0
        self.jobs=[];self.original_focus=1.;self.target=1.;self.registered=None
        self.timer=QTimer(self);self.timer.setInterval(120);self.timer.setSingleShot(True);self.timer.timeout.connect(self.refresh)
        shell=QWidget();shell.setObjectName('shell');self.setCentralWidget(shell)
        base=layout(shell,gap=0)
        top=QFrame();top.setObjectName('top');bar=layout(top,True,13,10)
        bar.setContentsMargins(21,13,20,13)
        mark=label();mark.setPixmap(logo().scaledToWidth(31,Qt.SmoothTransformation))
        bar.addWidget(mark);bar.addWidget(label('Jiangtherapee   /   Bokeh Lab','brand'))
        bar.addSpacing(16)
        self.name=label('','sub');bar.addWidget(self.name);bar.addStretch()
        self.openButton=button('打开照片',self.choose,tip='Ctrl + O')
        self.saveButton=button('导出成片',self.export,'primary','Ctrl + S')
        self.saveButton.setEnabled(False)
        bar.addWidget(self.openButton);bar.addWidget(self.saveButton);base.addWidget(top)
        self.progress=QProgressBar();self.progress.setRange(0,1);self.progress.setValue(0);self.progress.setTextVisible(False)
        base.addWidget(self.progress)
        mid=layout(row=True,gap=0);base.addLayout(mid,1)
        view=layout(gap=0);mid.addLayout(view,1)
        self.canvas=Canvas();view.addWidget(self.canvas,1)
        self.canvas.focus.connect(self.click);self.canvas.open.connect(self.choose)
        tools=QFrame();tools.setObjectName('bottom')
        shelf=layout(tools,True,12)
        self.compare=button('左右对比',self.toggle,tip='同一套显影设置下比较虚化前后');self.compare.setCheckable(True)
        self.before=button('按住看原片',tip='按住空格')
        self.before.pressed.connect(lambda:self.previous(True));self.before.released.connect(lambda:self.previous(False))
        self.zoom=label('1.0×','sub')
        self.canvas.zoomed.connect(self.zoom.setText)
        for x in (self.before,self.compare):shelf.addWidget(x)
        shelf.addStretch()
        for x in (button('−',lambda:self.zoomBy(.8),'quiet'),self.zoom,
                  button('＋',lambda:self.zoomBy(1.25),'quiet'),button('适应窗口',lambda:self.canvas.scale(1,QPointF()),'quiet')):
            shelf.addWidget(x)
        view.addWidget(tools)
        scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setFixedWidth(338)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        mid.addWidget(scroll)
        side=QWidget();side.setObjectName('side');self.side=side
        scroll.setWidget(side)
        s=layout(side,False,20,10)
        self.route=QComboBox()
        self.route.addItem('SHARP   ·   原构图','sharp')
        self.route.addItem('SHARP   ·   中央 35 mm','crop')
        if large35.WORKER.is_file() and jtl.available():
            self.route.addItem('Large   ·   35 AA  ƒ/2','large')
        s.addWidget(self.route)
        self.makeLarge=button('生成 Large 成片',self.generateLarge,'primary')
        self.makeLarge.hide()
        s.addWidget(self.makeLarge)
        self.optical=QWidget()
        column=s
        column.addWidget(self.optical)
        s=layout(self.optical,gap=10)
        self.renderer=QComboBox()
        self.renderer.setAccessibleName('光圈成像方式')
        self.renderer.addItem('JGB   ·   三维高斯光瞳积分','spatial')
        self.renderer.addItem('ML-Bokeh   ·   圆瞳','ml')
        self.renderer.addItem('JGB   ·   分层渲染','layers')
        s.addWidget(self.renderer)
        self.pupilRadius=spin(0.,500.,0.,.5,5)
        self.pupilRadius.setSpecialValueText('匹配目标镜头离焦量')
        self.pupilRadius.setPrefix('圆瞳半径  ')
        self.pupilRadius.setSuffix(' mm')
        self.pupilRadius.setToolTip('使用高斯原色与圆形光瞳。填 0 时匹配下方镜头的离焦量。选择关闭 JTL 可以查看光学结果。')
        self.pupilRadius.hide()
        s.addWidget(self.pupilRadius)
        self.samples=spin(1,4096,512,64,0)
        self.samples.setPrefix('圆瞳采样  ')
        self.samples.setSuffix(' 视点')
        self.samples.hide()
        s.addWidget(self.samples)
        row(s,label('目标镜头','heading'),None,label(str(len(catalog()))+' 处方','tag'))
        self.lens=self.lensPicker()
        s.addWidget(self.lens)
        self.lensInfo=label('','sub');s.addWidget(self.lensInfo)
        self.cfg=QComboBox();s.addWidget(self.cfg)
        self.fn=spin(0.,64,0.,.1,2);self.fn.setSpecialValueText('全开');self.fn.setMinimumWidth(107)
        row(s,label('光圈   ƒ /'),None,self.fn)
        self.slider=QSlider(Qt.Horizontal);self.slider.setRange(0,100)
        s.addWidget(self.slider)
        self.left=label('','sub')
        self.middle=label('','sub');self.right=label('','sub')
        row(s,self.left,None,self.middle,None,self.right)
        def line():
            s.addSpacing(3);s.addWidget(label('','line'));s.addSpacing(3)
        line()
        self.distance=label('—','metric')
        row(s,label('对焦平面','heading'),None,self.distance)
        self.near=button('←  近一点',lambda:self.nudge(1),tip='朝相机移动 0.01 D')
        self.far=button('远一点  →',lambda:self.nudge(-1),tip='向背景移动 0.01 D')
        row(s,self.near,self.far)
        self.delta=label('点选画面指定焦点','sub')
        row(s,self.delta,None,button('复位',self.reset,'quiet'))
        self.anchorBtn=button('以当前点作为原拍摄焦面',self.anchor)
        s.addWidget(self.anchorBtn)
        line()
        s=column
        credit=label(f'<a style="color:#c9ee91;text-decoration:none" href="{jtl.URL}">Jiangtherapee-to-Leica ↗</a>','sub')
        credit.setOpenExternalLinks(True)
        credit.setToolTip(jtl.URL)
        row(s,label('JTL 显影','heading'),None,credit)
        self.lookMode=QComboBox()
        external10=(jtl.JTL/'m9-profiles'/'M10-R.csv').is_file()
        label10='M10-R   ·   外部响应' if external10 else 'M10-R   ·   固件双光源标定'
        for key,name in jtl.MODES.items():
            self.lookMode.addItem({'m9':'M9   ·   KAF-18500','m10r':label10}.get(key,name),key)
        self.lookMode.setItemData(self.lookMode.findData('m10r'),
            '使用外部 M10-R.csv 的通道比例。' if external10 else
            '用 M10-R 固件的 2850 K 和 6807 K 矩阵标定估计光谱。测光、SHARP 和 Large 共用同一响应。',Qt.ToolTipRole)
        if not jtl.available():self.lookMode.setCurrentIndex(self.lookMode.findData('off'))
        s.addWidget(self.lookMode)
        self.tone=QWidget()
        panel=layout(self.tone,gap=5)
        self.ev=spin(-3.,3.,0.,.1,2);self.ev.setSuffix(' EV');self.ev.setMinimumWidth(107)
        self.resetGrade=button('复位',self.resetLook,'quiet')
        self.autoGain=QCheckBox('自动增益')
        self.autoGain.setChecked(True)
        self.autoGain.setToolTip('根据原片匹配亮度。关闭时以 0 EV 为基准，保留曝光补偿和机身自动白平衡。')
        panel.addWidget(self.autoGain)
        row(panel,label('曝光补偿'),self.resetGrade,None,self.ev)
        default=jtl.Look()
        self.powerLabel,self.light,self.power=percent_row(panel,'局部重打光',default.strength)
        _,self.shoulderSlider,self.shoulder=percent_row(panel,'高光压缩',default.shoulder)
        _,self.chromaSlider,self.chroma=percent_row(panel,'降彩噪',default.chroma)
        self.meter=label('原片自动测光','sub');self.meter.setWordWrap(True)
        panel.addWidget(self.meter);s.addWidget(self.tone)
        self.autoGain.toggled.connect(self.lookChanged)
        self.lookMode.currentIndexChanged.connect(self.lookChanged)
        for widget in (self.ev,self.chroma,self.shoulder,self.light):
            widget.valueChanged.connect(self.lookChanged)
        line()
        self.exportFormat=QComboBox();self.exportFormat.setAccessibleName('导出格式')
        self.exportFormat.setMinimumWidth(164)
        row(s,label('导出格式','heading'),None,self.exportFormat)
        self.jpegLabel,self.jpegSlider,self.jpegQuality=percent_row(s,'JPEG 质量',DEFAULT_JPEG_QUALITY,minimum=1)
        self.jpegSlider.setToolTip('仅影响 JPEG 保存质量，使用 4:4:4 色度采样。')
        self.exportFormat.currentIndexChanged.connect(self.updateQuality)
        self.lookChanged()
        line()
        row(s,label('原片参数','heading'),None,button('重读照片参数',self.resetMetadata,'quiet'))
        self.metadata=label('打开后自动读取 EXIF','sub');self.metadata.setWordWrap(True);s.addWidget(self.metadata)
        self.fl=spin(.5,4000,8.71);self.eq=spin(1,4000,35.,1.,1)
        self.ap=spin(.4,128,1.7)
        for txt,v in [('实际焦距   mm',self.fl),('等效焦距   mm',self.eq),('拍摄光圈   ƒ /',self.ap)]:
            v.setMinimumWidth(109);row(s,label(txt),None,v)
        self.sourceBox=button('展开输入镜头与口径蚀  ﹀',self.expand,'quiet')
        self.sourceBox.setCheckable(True);s.addWidget(self.sourceBox)
        self.extra=QWidget();more=layout(self.extra)
        self.inputLens=self.lensPicker(True);more.addWidget(self.inputLens)
        self.quality=QComboBox()
        self.quality.addItems(['约略估计','采用记录值','接近标定值'])
        self.capture=spin(0,500,0,.01,3);self.capture.setSpecialValueText('从画面估计')
        self.capture.setToolTip('只填拍摄时独立知道的距离。填 0 时沿用原片的焦点估计。')
        self.capture.setMinimumWidth(120)
        row(more,label('拍摄距离   m'),None,self.capture)
        _,self.cutSlider,self.cut=percent_row(more,'边角瞳孔截切',27,85)
        row(more,label('输入可信度'),None,self.quality)
        self.edgeLimit=QCheckBox('用原片边缘约束离焦量')
        self.edgeLimit.setChecked(True)
        self.edgeLimit.setToolTip('手机输入中，多处实测边缘比预计光斑更窄时，限制过大的离焦量。关闭后保留原估计。')
        more.addWidget(self.edgeLimit)
        s.addWidget(self.extra);self.extra.hide()
        self.warning=label('','sub');self.warning.setWordWrap(True);s.addWidget(self.warning)
        s.addStretch()
        end=QFrame();end.setObjectName('bottom');foot=layout(end,True,9)
        foot.setContentsMargins(18,9,18,9)
        self.status=label('就绪','sub');foot.addWidget(self.status,1)
        self.dim=label('','sub');foot.addWidget(self.dim);base.addWidget(end)
        self.lens.currentIndexChanged.connect(self.configs)
        self.cfg.currentIndexChanged.connect(self.profile)
        self.fn.valueChanged.connect(self.aperture)
        self.slider.valueChanged.connect(self.adjust)
        self.configs()
        self.eq.valueChanged.connect(self.change)
        for v in (self.fl,self.ap,self.cut):v.valueChanged.connect(self.change)
        self.quality.currentIndexChanged.connect(self.change)
        self.edgeLimit.toggled.connect(self.change)
        self.capture.valueChanged.connect(self.setCapture)
        self.inputLens.currentIndexChanged.connect(self.change)
        self.route.currentIndexChanged.connect(self.switchRoute)
        self.renderer.currentIndexChanged.connect(self.changeRenderer)
        self.pupilRadius.valueChanged.connect(self.changeRenderer)
        self.samples.valueChanged.connect(self.change)
        for seq,fn in [('Ctrl+O',self.choose),('Ctrl+S',self.export),('[',lambda:self.nudge(1)),(']',lambda:self.nudge(-1))]:
            QShortcut(QKeySequence(seq),self,activated=fn)
        self.controls(False)
    def switchRoute(self):
        active=self.route.currentData()=='large'
        self.optical.setVisible(not active)
        self.makeLarge.setVisible(active)
        self.makeLarge.setEnabled(self.fullPhoto is not None)
        for i in range(self.lookMode.count()):
            self.lookMode.model().item(i).setEnabled(not active or self.lookMode.itemData(i) in jtl.SPECTRAL)
        if active and self.lookMode.currentData() not in jtl.SPECTRAL:
            with QSignalBlocker(self.lookMode):self.lookMode.setCurrentIndex(0)
        self.sourceBox.setVisible(not active)
        self.extra.setVisible(not active and self.sourceBox.isChecked())
        self.updateFormats()
        if self.fullPhoto is not None:
            self.revision+=1;self.timer.stop();self.busy(True)
            self.activatePhoto(self.fullPhoto)
    def generateLarge(self):
        if self.lock or self.large is None:return
        self.busy(True)
        session,look=self.large,self.lookSettings()
        def task(progress):
            from .sharp_scene import release
            release()
            return session.render(look,progress)
        def shown(result):
            before,self.largeCodes,info=result
            self.canvas.compare=self.compare.isChecked()
            self.canvas.matched=pix(rgb8(before));self.canvas.after=pix(rgb8(self.largeCodes))
            self.canvas.update()
            self.meter.setText(('自动增益  ' if look.auto_gain else '手动曝光  ')+
                               f"{info['ev']/100:+.2f} EV\n{info['body']}")
            self.busy(False)
            self.status.setText('Large  ·  35 AA  ƒ/2  ·  16 位成片已就绪')
        self.run(task,shown)
    def lookSettings(self):
        return jtl.Look(self.lookMode.currentData(),self.light.value(),round(self.ev.value()*100),
                        int(self.chroma.value()),int(self.shoulder.value()),self.autoGain.isChecked())
    def resetLook(self):
        default=jtl.Look()
        # Block only the downstream controls so the paired widgets stay synced.
        with QSignalBlocker(self.light), QSignalBlocker(self.chroma), QSignalBlocker(self.shoulder), QSignalBlocker(self.ev):
            self.power.setValue(default.strength)
            self.chromaSlider.setValue(default.chroma)
            self.shoulderSlider.setValue(default.shoulder)
            self.ev.setValue(default.compensation/100)
        self.lookChanged()
    def lookChanged(self,*args):
        look=self.lookSettings()
        self.tone.setVisible(look.target!='off')
        self.updateFormats()
        self.powerLabel.setText('生动强度' if look.target=='vivid' else '局部重打光')
        for widget in (self.light,self.power):widget.setAccessibleName(self.powerLabel.text())
        if self.large is not None:
            self.largeCodes=None
            self.canvas.matched=self.canvas.after=None;self.canvas.update()
            self.controls(False)
            self.meter.setText('参数已更新，点击生成')
            return
        self.change()
    def lensPicker(self,source=False):
        box=QComboBox();box.setEditable(True);box.setInsertPolicy(QComboBox.NoInsert)
        box.setMaximumWidth(294);box.setMaxVisibleItems(15);box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        if source:box.addItem('通用镜头 · 估计入瞳','')
        for key,d in sorted(catalog().items(),key=lambda x:(x[1]['brand'],x[1]['name'])):
            n=d['name'];brand=d['brand'].split()[-1]
            box.addItem((brand+' ' if brand.lower() not in n.lower() else '')+n,key)
        if not source:box.setCurrentIndex(box.findData(DEFAULT_LENS))
        c=box.completer();c.setFilterMode(Qt.MatchContains);c.setCaseSensitivity(Qt.CaseInsensitive)
        box.view().setMinimumWidth(460)
        box.lineEdit().setCursorPosition(0)
        box.currentIndexChanged.connect(lambda:QTimer.singleShot(0,lambda:box.lineEdit().setCursorPosition(0)))
        box.lineEdit().editingFinished.connect(lambda:box.setEditText(box.itemText(box.currentIndex())))
        return box
    def configs(self):
        d=prescription(self.lens.currentData())
        with QSignalBlocker(self.cfg):
            self.cfg.clear()
            for i,cf in enumerate(d.get('cfgs') or [{}]):
                self.cfg.addItem('自动对焦结构  ·  35 AA' if i==0 and self.lens.currentData()==DEFAULT_LENS else '结构  ·  '+str(cf.get('title') or i+1))
        self.cfg.setVisible(self.cfg.count()>1)
        self.profile()
    def profile(self):
        key=self.lens.currentData()
        d=prescription(key);cf=(d.get('cfgs') or [{}])[self.cfg.currentIndex()]
        self.maxap=float(cf.get('fno') or d['fno'] or 2)
        if key==DEFAULT_LENS and self.cfg.currentIndex()==0:self.maxap=2.
        self.maxstop=max(22.,self.maxap*1.5)
        self.right.setText('ƒ/'+format(self.maxstop,'.3g'))
        self.middle.setText('ƒ/'+format(math.sqrt(self.maxstop*self.maxap),'.2g'))
        self.lensInfo.setText(catalog()[key]['brand']+'   ·   '+str(catalog()[key].get('origin') or '处方'))
        self.lens.setToolTip(catalog()[key]['name'])
        QTimer.singleShot(0,lambda:self.lens.lineEdit().setCursorPosition(0))
        self.left.setText(f'全开   ƒ/{self.maxap:g}')
        self.fn.setValue(0);self.slider.setValue(0);self.change()
        self.left.setText(f'全开   ƒ/{self.maxap:.2f}')
    def aperture(self):
        x=self.fn.value()
        with QSignalBlocker(self.slider):
            self.slider.setValue(0 if x<=self.maxap else round(100*math.log(x/self.maxap)/math.log(self.maxstop/self.maxap)))
        self.change()
    def adjust(self,v):
        with QSignalBlocker(self.fn):
            self.fn.setValue(self.maxap*(self.maxstop/self.maxap)**(v/100) if v else 0)
        self.change()
    def expand(self,on):
        self.extra.setVisible(on);self.sourceBox.setText('收起输入镜头与口径蚀  ︿' if on else '展开输入镜头与口径蚀  ﹀')
    def controls(self,v):
        for x in (self.saveButton,self.before,self.compare,self.near,self.far,self.anchorBtn):x.setEnabled(v)
    def toggle(self,v):
        if (v and self.scene is not None and self.canvas.matched is None
                and self.lookSettings().target!='off'):
            # Defer the second development pass until the comparison is visible.
            self.change()
            return
        self.canvas.compare=v;self.canvas.update()
    def previous(self,v):
        self.canvas.preview=v;self.canvas.update()
    def zoomBy(self,k):
        self.canvas.scale(self.canvas.zoom*k,QPointF(self.canvas.rect().center()))
    def keyPressEvent(self,e):
        if e.key()==Qt.Key_Space:self.previous(True)
        else:super().keyPressEvent(e)
    def keyReleaseEvent(self,e):
        if e.key()==Qt.Key_Space and not e.isAutoRepeat():self.previous(False)
        else:super().keyReleaseEvent(e)
    def dragEnterEvent(self,e):
        if e.mimeData().hasUrls():e.acceptProposedAction()
    def dropEvent(self,e):
        if not self.lock:self.openPhoto(e.mimeData().urls()[0].toLocalFile())
    def choose(self):
        if self.lock:return
        path,_=QFileDialog.getOpenFileName(self,'打开照片','','照片 ('+' '.join('*'+x for x in sorted(RAWS|JPEGS))+')')
        if path:self.openPhoto(path)
    def busy(self,v):
        self.lock=v;self.openButton.setEnabled(not v);self.side.setEnabled(not v)
        self.controls(not v and (self.scene is not None or self.largeCodes is not None))
    def run(self,fn,done,revision=None):
        job=Job(fn);self.jobs.append(job)
        self.progress.setRange(0,0)
        started=time.monotonic()
        timer=QTimer(self)
        message=''
        def tick():
            if message and job in self.jobs and (revision is None or revision==self.revision):
                self.status.setText(f'{message}   ·   已用 {int(time.monotonic()-started)} 秒')
        def status(text):
            nonlocal message
            message=text
            tick()
        timer.timeout.connect(tick)
        timer.start(1000)
        job.events.status.connect(status)
        def finish():
            timer.stop();timer.deleteLater()
            self.jobs.remove(job)
            if not self.jobs:self.progress.setRange(0,1);self.progress.setValue(0)
        def complete(result):
            finish();done(result)
        def error(msg):
            finish()
            if revision is not None and revision!=self.revision:return
            self.busy(False)
            if revision is not None:self.saveButton.setEnabled(False)
            self.status.setText('操作未完成')
            QMessageBox.warning(self,'Bokeh Lab',msg[:740])
        job.events.done.connect(complete);job.events.error.connect(error)
        self.pool.start(job)
    def openPhoto(self,path):
        if self.lock or not path:return
        self.timer.stop();self.revision+=1
        self.busy(True);self.status.setText('读取照片…')
        self.run(lambda p:load(path,p),self.loaded)
    def loaded(self,photo):
        self.fullPhoto=photo
        self.activatePhoto(photo,reset=True)
    def activatePhoto(self,photo,reset=False):
        self.large=self.largeCodes=None
        route=self.route.currentData()
        if route!='sharp':
            try:photo=large35.crop35(photo)
            except ValueError as exc:
                self.photo=self.pipeline=self.scene=None
                self.canvas.after=self.canvas.matched=self.canvas.source=None;self.canvas.update()
                self.busy(False);self.makeLarge.setEnabled(False)
                self.status.setText(str(exc)+' 可切回原构图。')
                return
        self.photo=photo;self.scene=None;self.pipeline=Pipeline(photo,m9=self.lookSettings().target=='m9')
        self.canvas.matched=None;self.meter.setText("原片自动测光" if self.autoGain.isChecked() else "手动曝光")
        if reset:self.resetLook()
        else:self.lookChanged()
        self.name.setText(photo.path.name[:37]);self.name.setToolTip(str(photo.path))
        h,w=photo.linear.shape[:2]
        origin={'raw':'原片矩阵','embedded':'内嵌原机矩阵','adc':'ADC 矩阵'}.get(photo.info.get('matrix_source'))
        self.dim.setText(f'{w} × {h}    /    '+('Linear RAW' if photo.template else 'sRGB')+
                         ('   ·   '+origin if origin else ''))
        self.dim.setToolTip(photo.info.get('matrix_detail',''))
        self.canvas.source=pix(photo.display(limit=2900,m9=self.pipeline.m9));self.canvas.after=None
        self.canvas.compare=False
        self.canvas.point=None;self.canvas.fit();self.zoom.setText('1.0×')
        self.resetMetadata()
        self.eq.setEnabled(route=='sharp')
        self.fl.setEnabled(route!='large');self.ap.setEnabled(route!='large')
        if route=='large':
            self.large=large35.Session(photo)
            self.makeLarge.setEnabled(True)
            self.warning.setText('中央 35 mm · 固定 35 AA 全开 · 保留原对焦')
            self.status.setText('调整 JTL 参数后点击生成 Large 成片')
            self.busy(False)
        else:
            self.warning.clear()
            self.analyze()
    def resetMetadata(self):
        if self.photo is None:return
        m=self.photo.info
        for v,k,d in [(self.fl,'focal',8.71),(self.eq,'equiv',35),(self.ap,'fnumber',1.7)]:
            with QSignalBlocker(v):v.setValue(m.get(k) or d)
        missing=[name for k,name in [('focal','实际焦距'),('equiv','等效焦距'),('fnumber','光圈')] if not m.get(k)]
        self.metadata.setText('未记录'+ '、'.join(missing)+'，请确认估计值' if missing else '已从照片读取   ·   可手动修正')
        with QSignalBlocker(self.quality):self.quality.setCurrentIndex(0 if missing else 1)
        with QSignalBlocker(self.inputLens):self.inputLens.setCurrentIndex(0)
        distance=m.get('distance')
        with QSignalBlocker(self.capture):self.capture.setValue(distance if distance and .04<distance<500 else 0.)
        self.setCapture()
    def analyze(self,*,retain_focus=False):
        self.busy(True);eq=self.eq.value();photo=self.photo
        flow,look=self.pipeline,self.lookSettings()
        previous=self.scene if retain_focus else None
        def task(p):
            from concurrent.futures import ThreadPoolExecutor
            from .sharp_scene import predict
            # The unblurred reference, WB and metering depend only on the
            # input. Hide that work behind the SHARP read and projection.
            with ThreadPoolExecutor(1) as pool:
                source=pool.submit(flow.reference,look,lambda _:None)
                rgb=photo.display(limit=3600,m9=flow.m9)
                table=predict(rgb,eq,p,spatial=True)
                p('投影高斯与遮挡层')
                scene=build(table,rgb,eq,anchor=previous.anchor if previous else None)
                import torch
                if torch.cuda.is_available():torch.cuda.empty_cache()
                if not source.done():p('JTL · 原片显影与测光')
                source.result()
            return scene
        def ready(scene):
            if previous is None:
                self.gotScene(scene)
                return
            # Keep the selected location and manual offset across a change
            # of exposure basis, even if the network's depth scale changes.
            point=self.canvas.point
            offset=self.target-previous.focus_at(*point)
            self.scene=scene
            self.registered=None
            if self.capture.value()<=0:
                self.original_focus=scene.focus
                self.target=max(.01,scene.focus_at(*point)+offset)
            self.busy(False);self.change()
        self.run(task,ready)
    def gotScene(self,scene):
        self.scene=scene;self.busy(False);self.setCapture()
    def setCapture(self,*args):
        self.registered=None
        if self.scene is None or self.lock:return
        self.canvas.point=self.scene.anchor
        d=self.capture.value()
        self.original_focus=self.target=1./max(.04,d) if d>0 else self.scene.focus
        self.change()
    def click(self,x,y):
        if self.lock or self.scene is None:return
        self.canvas.point=(x,y)
        self.target=self.scene.focus_at(x,y)
        if self.registered is not None:
            a,b,alpha=self.registered
            i=min(a.shape[1]-1,max(0,int(a.shape[1]*x)))
            j=min(a.shape[0]-1,max(0,int(a.shape[0]*y)))
            box=np.s_[max(0,j-3):j+4,max(0,i-3):i+4]
            q=a if alpha[box].mean()>.38 else b
            valid=q[box][q[box]>.002]
            if valid.size:self.target=float(np.median(valid))
        self.canvas.update();self.change()
    def reset(self):
        self.target=self.original_focus
        if self.scene:self.canvas.point=self.scene.anchor
        self.canvas.update();self.change()
    def nudge(self,sign):
        if self.scene is None or self.lock:return
        self.target=max(.01,self.target+sign*.01)
        self.change()
    def anchor(self):
        if self.scene is None or self.lock:return
        if self.capture.value()>0:
            with QSignalBlocker(self.capture):self.capture.setValue(0.)
            self.target=self.scene.focus_at(*self.canvas.point)
        self.registered=None
        self.original_focus=self.target;self.scene.anchor=self.canvas.point;self.change()
    def changeRenderer(self):
        reference=self.renderer.currentData()=='ml'
        self.pupilRadius.setVisible(reference)
        self.samples.setVisible(reference)
        self.edgeLimit.setEnabled(not reference)
        for widget in (self.lens,self.cfg,self.slider,self.fn):
            widget.setEnabled(not reference or self.pupilRadius.value()==0.)
        self.change()
    def settings(self):
        mode=self.renderer.currentData()
        return Settings(self.lens.currentData(),self.fn.value(),self.cfg.currentIndex(),
            self.fl.value(),self.eq.value(),self.ap.value(),self.original_focus,self.target,
            [.40,.75,.96][self.quality.currentIndex()],self.cut.value()/100,self.inputLens.currentData() or '',
            local=self.edgeLimit.isChecked(),register=self.capture.value()>0 and not self.inputLens.currentData(),
            spatial=mode!='layers',
            ml_radius_mm=self.pupilRadius.value() if mode=='ml' else None,
            ml_samples=int(self.samples.value()) if mode=='ml' else 512)
    def change(self,*args):
        if self.lock or self.scene is None:return
        self.distance.setText(f'≈ {1/self.target:.3f} m')
        delta=100*(1/self.target-1/self.original_focus)
        self.delta.setText(f'相对原焦面  {delta:+.1f} cm')
        self.revision+=1;self.timer.start();self.saveButton.setEnabled(False)
    def refresh(self):
        if self.lock or self.scene is None:return
        m9=self.lookSettings().target=='m9'
        if self.pipeline.m9!=m9 and self.photo.baseline_ev:
            self.pipeline=Pipeline(self.photo,m9=m9)
            self.canvas.matched=None
            self.canvas.source=pix(self.photo.display(limit=2900,m9=m9))
            self.analyze(retain_focus=True);return
        if self.scene.equiv!=self.eq.value():
            self.analyze();return
        rev=self.revision;flow=self.pipeline;scene=self.scene;s=self.settings();look=self.lookSettings()
        comparison=self.compare.isChecked()
        def task(p):
            if rev!=self.revision:return None
            return flow.preview(scene,s,look,p,lambda:rev!=self.revision,comparison=comparison)
        def shown(result):
            if rev!=self.revision or result is None:return
            x,stats,self.registered,details,before=result
            self.meter.setText(details)
            self.canvas.matched=pix(before) if before is not None else None
            self.canvas.compare=self.compare.isChecked()
            self.canvas.after=pix(x);self.canvas.update()
            self.saveButton.setEnabled(True)
            prefix='原光学设置保持不变' if not stats.measured_n else f'预览就绪    ·    {stats.backend}    ·    有效 ƒ/{stats.measured_n:.2f}'
            if stats.ml_radius_mm:
                prefix=f'ML-Bokeh · {stats.pupil_views} 视点 · 圆瞳半径 {stats.ml_radius_mm:.3f} mm'
            self.status.setText(prefix+'    ·    '+jtl.MODES[look.target]+'    ·    空格看原片')
            alerts=[]
            if s.spatial and stats.measured_n and not stats.pupil_views:
                alerts.append('三维积分不可用，预览采用分层渲染。')
            if stats.extrapolated:alerts.append('近摄距离超出处方记录，采用外推。')
            if not stats.ml_radius_mm and s.lens==DEFAULT_LENS and s.config==0 and not stats.finite and stats.measured_n:alerts.append('超出 35 AA 对焦表，采用通用模型。')
            if stats.votes:alerts.append(f'边缘采样 {stats.votes} 处，逆深度倍率 {stats.scale:.2f}。')
            if stats.near_slope<1.:alerts.append(f'按实测边缘约束近景离焦，倍率 {stats.near_slope:.2f}。')
            if stats.narrowed:alerts.append('外场缺少有效光线，采用较小的入射角。')
            if stats.inverse_limited:alerts.append('部分原有模糊较强，移焦恢复受限。')
            if stats.capped:alerts.append('极大离焦半径已达到计算上限。')
            self.warning.setText(' '.join(alerts))
        self.run(task,shown,rev)
    def updateQuality(self):
        enabled=self.exportFormat.currentData()=='.jpg'
        for widget in (self.jpegLabel,self.jpegSlider,self.jpegQuality):widget.setEnabled(enabled)
    def updateFormats(self):
        formats={'.jpg':'JPEG'}
        if self.lookMode.currentData()=='off':
            formats['.png']='PNG'
        else:
            formats.update({'.tif':'16 位 TIFF','.png':'16 位 PNG'})
        if self.photo is not None and self.photo.template and self.route.currentData()=='sharp':
            formats['.dng']='线性 DNG · 仅光学'
        if formats==getattr(self,'formats',None):return
        self.formats=formats
        selected=self.exportFormat.currentData()
        with QSignalBlocker(self.exportFormat):
            self.exportFormat.clear()
            for ext,name in formats.items():self.exportFormat.addItem(name,ext)
            if selected in formats:self.exportFormat.setCurrentIndex(self.exportFormat.findData(selected))
        self.updateQuality()
    def export(self):
        if not self.saveButton.isEnabled():return
        photo=self.photo;look=self.lookSettings()
        ext=self.exportFormat.currentData()
        filters={f'{self.formats[key]} (*{key})':key for key in [ext,*[k for k in self.formats if k!=ext]]}
        suffix='-Bokeh'
        if look.target!='off' and ext!='.dng':suffix+='-'+jtl.MODES[look.target]
        if self.large is not None:suffix='-Large-35AA-'+jtl.MODES[look.target]
        folder=photo.path.parent
        if folder.drive.upper() in ('G:','I:'):
            folder=HOME/'exports'
            folder.mkdir(exist_ok=True,parents=True)
        path,selected=QFileDialog.getSaveFileName(self,'导出新照片',str(folder/(photo.path.stem+suffix+ext)),';;'.join(filters))
        if not path:return
        chosen=filters.get(selected,ext)
        target=Path(path)
        typed=target.suffix.lower()
        # Some native dialogs keep the suggested extension after switching filters.
        if not typed or (typed==ext and chosen!=ext):
            target=target.with_suffix(chosen)
            if target.exists() and QMessageBox.question(self,'确认覆盖',f'“{target.name}” 已存在。要替换吗？')!=QMessageBox.Yes:return
        actual={'.jpeg':'.jpg','.tiff':'.tif'}.get(target.suffix.lower(),target.suffix.lower())
        if actual not in self.formats:
            QMessageBox.warning(self,'导出格式','请使用当前可选的文件扩展名。')
            return
        self.exportFormat.setCurrentIndex(self.exportFormat.findData(actual))
        self.saveTo(str(target))
    def saveTo(self,path):
        flow=self.pipeline;scene=self.scene;s=self.settings();look=self.lookSettings()
        self.jpegQuality.interpretText()
        quality=self.jpegSlider.value()
        self.busy(True)
        def task(p):
            if self.large is not None:return save_codes(self.photo,path,self.largeCodes,jpeg_quality=quality)
            return flow.save(path,scene,s,look,p,jpeg_quality=quality)
        def done(out):
            self.busy(False)
            mode='线性 DNG · 未显影' if out.suffix.lower()=='.dng' else jtl.MODES[look.target]
            if self.large is None and flow.export_stats.measured_n:
                stats=flow.export_stats
                if stats.ml_radius_mm:mode+=f' · ML-Bokeh 圆瞳 {stats.pupil_views} 视点'
                elif not stats.pupil_views:mode+=' · 分层渲染 · '+stats.backend
                else:mode+=' · '+stats.backend
            self.status.setText('已保存    '+mode+'    ·    '+out.name);self.status.setToolTip(str(out))
        self.run(task,done)

def main():
    a=QApplication(sys.argv);a.setStyle('Fusion');a.setStyleSheet(QSS)
    w=Editor();w.show()
    if len(sys.argv)>1:w.openPhoto(sys.argv[1])
    return a.exec()

if __name__=='__main__':sys.exit(main())
