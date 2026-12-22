"""Jiangtherapee Bokeh Lab · Qt desktop editor."""
from dataclasses import replace
import math, os, sys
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
from .files import load,RAWS,JPEGS
from .optics import Settings,catalog,prescription
from .render import render
from .scene import build
from .config import DEFAULT_LENS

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
        self.preview=False;self.compare=False;self.split=.33;self.point=None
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
                p.save();p.setClipRect(QRectF(r.left(),r.top(),self.split*r.width(),r.height()));draw(self.source);p.restore()
                p.setPen(QPen(QColor('#efefeb'),1.3));p.drawLine(QPointF(x,r.top()),QPointF(x,r.bottom()))
                p.setBrush(QColor('#1f2627'));p.drawEllipse(QPointF(x,r.center().y()),16,16)
                p.drawText(QRectF(x-15,r.center().y()-15,30,30),Qt.AlignCenter,'‹  ›')
                for j,t in enumerate(('原片','渲染')):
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
        self.photo=self.scene=None;self.lock=False;self.revision=0
        self.jobs=[];self.original_focus=1.;self.target=1.;self.registered=None
        self.timer=QTimer(self);self.timer.setInterval(240);self.timer.setSingleShot(True);self.timer.timeout.connect(self.refresh)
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
        self.compare=button('左右对比',self.toggle);self.compare.setCheckable(True)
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
        self.cut=spin(0,.85,.27,.05)
        self.quality=QComboBox()
        self.quality.addItems(['约略估计','采用记录值','接近标定值'])
        self.capture=spin(0,500,0,.01,3);self.capture.setSpecialValueText('从画面估计')
        self.capture.setToolTip('只填拍摄时独立知道的距离。填 0 时沿用原片的焦点估计。')
        self.capture.setMinimumWidth(120)
        row(more,label('拍摄距离   m'),None,self.capture)
        row(more,label('边角瞳孔截切'),None,self.cut)
        row(more,label('输入可信度'),None,self.quality)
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
        self.capture.valueChanged.connect(self.setCapture)
        self.inputLens.currentIndexChanged.connect(self.change)
        for seq,fn in [('Ctrl+O',self.choose),('Ctrl+S',self.export),('[',lambda:self.nudge(1)),(']',lambda:self.nudge(-1))]:
            QShortcut(QKeySequence(seq),self,activated=fn)
        self.controls(False)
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
        self.controls(not v and self.scene is not None)
    def run(self,fn,done):
        job=Job(fn);self.jobs.append(job)
        self.progress.setRange(0,0)
        job.events.status.connect(self.status.setText)
        def finish():
            self.jobs.remove(job)
            if not self.jobs:self.progress.setRange(0,1);self.progress.setValue(0)
        def complete(result):
            finish();done(result)
        def error(msg):
            finish();self.busy(False)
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
        self.photo=photo;self.scene=None
        self.name.setText(photo.path.name[:37]);self.name.setToolTip(str(photo.path))
        h,w=photo.linear.shape[:2]
        self.dim.setText(f'{w} × {h}    /    '+('Linear RAW' if photo.template else 'sRGB'))
        self.canvas.source=pix(photo.display(limit=2900));self.canvas.after=None
        self.canvas.point=None;self.canvas.fit();self.zoom.setText('1.0×')
        self.resetMetadata()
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
    def analyze(self):
        self.busy(True);eq=self.eq.value();photo=self.photo
        def task(p):
            from .sharp_scene import predict
            rgb=photo.display(limit=3600)
            table=predict(rgb,eq,p)
            p('投影高斯与遮挡层')
            scene=build(table,rgb,eq)
            import torch
            if torch.cuda.is_available():torch.cuda.empty_cache()
            return scene
        self.run(task,self.gotScene)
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
        if self.registered is not None and self.capture.value()>0:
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
    def settings(self):
        return Settings(self.lens.currentData(),self.fn.value(),self.cfg.currentIndex(),
            self.fl.value(),self.eq.value(),self.ap.value(),self.original_focus,self.target,
            [.40,.75,.96][self.quality.currentIndex()],self.cut.value(),self.inputLens.currentData() or '',register=self.capture.value()>0 and not self.inputLens.currentData())
    def change(self,*args):
        if self.lock or self.scene is None:return
        self.distance.setText(f'≈ {1/self.target:.3f} m')
        delta=100*(1/self.target-1/self.original_focus)
        self.delta.setText(f'相对原焦面  {delta:+.1f} cm')
        self.revision+=1;self.timer.start();self.saveButton.setEnabled(False)
    def refresh(self):
        if self.lock or self.scene is None:return
        if self.scene.equiv!=self.eq.value():
            self.analyze();return
        rev=self.revision;photo=self.photo;scene=self.scene;s=self.settings()
        def task(p):
            if rev!=self.revision:return None
            data=[]
            def track(image,alpha,a,b,bank):
                if s.register:data.append((a,b,alpha))
                return a,b
            y,stats=render(photo.linear,scene,s,960,p,photo.template is not None,correction=track)
            return photo.display(y),stats,data
        def shown(result):
            if rev!=self.revision or result is None:return
            x,stats,data=result
            self.registered=data[0] if data else None
            self.canvas.after=pix(x);self.canvas.update()
            self.saveButton.setEnabled(True)
            self.status.setText('原光学设置保持不变' if not stats.measured_n else f'预览就绪    ·    有效 ƒ/{stats.measured_n:.2f}    ·    点图移焦    /    滚轮缩放    /    空格看原片')
            alerts=[]
            if stats.extrapolated:alerts.append('近摄距离超出处方记录，采用外推。')
            if s.lens==DEFAULT_LENS and s.config==0 and not stats.finite and stats.measured_n:alerts.append('超出 35 AA 对焦表，采用通用模型。')
            if stats.votes:alerts.append(f'边缘采样 {stats.votes} 处，逆深度倍率 {stats.scale:.2f}。')
            if stats.narrowed:alerts.append('外场缺少有效光线，采用较小的入射角。')
            if stats.inverse_limited:alerts.append('部分原有模糊较强，移焦恢复受限。')
            if stats.capped:alerts.append('极大离焦半径已达到计算上限。')
            self.warning.setText(' '.join(alerts))
        self.run(task,shown)
    def export(self):
        if not self.saveButton.isEnabled():return
        photo=self.photo;scene=self.scene;s=self.settings()
        filters=(['线性 DNG (*.dng)'] if photo.template else [])+['JPEG (*.jpg)','PNG (*.png)']
        path,_=QFileDialog.getSaveFileName(self,'导出新照片',str(photo.path.with_name(photo.path.stem+'-Bokeh'+('.dng' if photo.template else '.jpg'))),';;'.join(filters))
        if path:self.saveTo(path)
    def saveTo(self,path):
        photo=self.photo;scene=self.scene;s=self.settings()
        self.busy(True)
        def task(p):
            y,stats=render(photo.linear,scene,s,0,p,photo.template is not None)
            return photo.save(path,y,p)
        def done(out):
            self.busy(False);self.status.setText('已保存    '+out.name);self.status.setToolTip(str(out))
        self.run(task,done)

def main():
    a=QApplication(sys.argv);a.setStyle('Fusion');a.setStyleSheet(QSS)
    w=Editor();w.show()
    if len(sys.argv)>1:w.openPhoto(sys.argv[1])
    return a.exec()

if __name__=='__main__':sys.exit(main())
