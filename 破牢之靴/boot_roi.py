"""破牢之靴视觉识别与 ROI 标定模块。

支持 Windows Graphics Capture（WGC）窗口截图和离线图片识别。
    python boot_roi.py --live --mode game --show
    python boot_roi.py screenshot.webp --mode game
所有矩形使用物理像素 [left, top, right, bottom) 半开区间。
本模块仅负责捕获、定位、识别及调试显示，不发送游戏按键。
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import time
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class Box:
    """半开区间矩形，支持尺寸计算、平移及归一化区域映射。"""
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self):
        return self.right - self.left

    @property
    def height(self):
        return self.bottom - self.top

    def tuple(self):
        return (self.left, self.top, self.right, self.bottom)

    def translate(self, dx, dy):
        return Box(self.left+dx, self.top+dy, self.right+dx, self.bottom+dy)

    def relative(self, rect):
        """将相对于当前框的归一化矩形 (x0, y0, x1, y1) 转为实际像素矩形。"""
        x0, y0, x1, y1 = rect
        return Box(round(self.left+x0*self.width),
                   round(self.top+y0*self.height),
                   round(self.left+x1*self.width),
                   round(self.top+y1*self.height))

    def center(self):
        return ((self.left+self.right)//2, (self.top+self.bottom)//2)


# 以下位置全部相对于识别出的小游戏外框，而非桌面或完整窗口。
# 各矩形是识别搜索区域，不代表游戏引擎中的精确碰撞边界。
COMMON = {
    "close": (.965, -.017, 1.017, .034),
}
MENU = {
    "menu_panel": (.156, .103, .844, .862),
    "menu_title": (.39, .128, .61, .195),
    "play": (.422, .831, .578, .883),
    "key_A": (.220, .272, .258, .308),
    "key_D": (.261, .272, .300, .308),
    "key_left": (.220, .313, .258, .351),
    "key_right": (.261, .313, .300, .351),
    "key_space": (.240, .367, .279, .405),
}
GAME = {
    "hud": (.150, .003, .850, .102),
    "lives": (.224, .025, .310, .079),
    "level": (.474, .025, .526, .080),
    "score": (.647, .025, .775, .080),
    "field": (.176, .102, .824, .995),
    "left_wall": (.158, .102, .176, .995),
    "right_wall": (.824, .102, .842, .995),
    "ceiling_exit": (.176, .097, .824, .121),
    "exit_hint_search": (.455, .185, .545, .305),
    "brick_search": (.176, .102, .824, .820),
    "boot_search": (.176, .102, .824, .980),
    "paddle_top_search": (.176, .835, .824, .890),
    "cart_search": (.176, .815, .824, .967),
    "aim_dot_search": (.176, .105, .824, .857),
    "prompt_search": (.31, .46, .69, .72),
}
PAUSED = {
    "pause_title": (.40, .407, .60, .465),
    "resume": (.370, .488, .630, .548),
    "leave": (.414, .578, .586, .620),
}
KEYS = {
    "position": {"left": ["a", "left"], "right": ["d", "right"], "confirm": "space"},
    "aim": {"left": ["a", "left"], "right": ["d", "right"], "launch": "space"},
    "tracking": {"left": ["a", "left"], "right": ["d", "right"], "stop": "release both"},
    "pause_menu": {"resume": "f9"},
    "menu": {"play": "mouse_left_click"},
    "all": {"close": "mouse_left_click"},
}


def true_runs(mask):
    m = np.r_[False, mask, False].astype(np.int8)
    return list(zip(np.flatnonzero(np.diff(m)==1), np.flatnonzero(np.diff(m)==-1)))


def locate_render(image):
    """从图像边缘定位白色窗口边框或近黑色留白区域。
    输入应为游戏窗口的截图，而非任意桌面截图。
    实时 WGC 图像在识别前会裁剪为 Windows 客户区。
    """
    a = np.asarray(image.convert("RGB"))
    h, w = a.shape[:2]
    if min(w,h)<320:
        raise ValueError("image is too small (minimum 320 pixels each dimension)")
    # 只取图像中间 76% 的范围，避免外层圆角影响检测。
    central = a[:, int(w*.12):int(w*.88):3]
    black = central.max(axis=2) <= 4
    white = central.min(axis=2) > 175
    white_fraction=white.mean(axis=1)
    useful = (black.mean(axis=1) < .94) & (white_fraction < .85)
    # 缩放后的标题栏边缘可能有少量抗锯齿的深色行。
    # 排除这些行，避免将其错误识别为游戏渲染区。
    chrome=[(a,b) for a,b in true_runs(white_fraction>=.85)
            if a<h*.035 and b-a>=5 and b<h*.12]
    if chrome:
        useful[:max(int(b) for a,b in chrome)]=False
    # 选取首尾连续区域，排除压缩噪声和孤立的标题栏像素行。
    runs = [(x,y) for x,y in true_runs(useful) if y-x>=5]
    if not runs:
        raise ValueError("no rendered rows found")
    top, bottom = int(runs[0][0]), int(runs[-1][1])
    if bottom-top < h*.45:
        raise ValueError("rendered area is too small")
    # 左右黑边检测仅裁除持续的近黑色边缘列。
    strip = a[int(top+(bottom-top)*.1):int(bottom-(bottom-top)*.1):3]
    useful_cols = (strip.max(axis=2)<=4).mean(axis=0) < .99
    col_runs = [(x,y) for x,y in true_runs(useful_cols) if y-x>=5]
    left, right = 0,w
    if col_runs:
        l,r = int(col_runs[0][0]),int(col_runs[-1][1])
        if l > w*.01: left=l
        if w-r > w*.01: right=r
    return Box(left, top, right, bottom)


def frame_guess(render):
    s = min(render.width, render.height)*8/9
    cx=(render.left+render.right)/2
    cy=(render.top+render.bottom)/2
    return Box(round(cx-s/2),round(cy-s/2),round(cx+s/2),round(cy+s/2))


def snap_side(profile, predicted, side, radius, s):
    """在狭窄的搜索带中寻找亮色外框线并定位其外缘。"""
    n = len(profile)
    lo,hi=max(0,predicted-radius),min(n,predicted+radius+1)
    outward = -1 if side in ("top","left") else 1
    offset = max(6,round(s*.009))
    indices=np.arange(lo,hi)
    outside=np.clip(indices+outward*offset,0,n-1)
    contrast=profile[indices]-profile[outside]
    # 优先选择对比度明显的边缘，同时约束其偏离预期位置的距离。
    score=contrast-abs(indices-predicted)*.4
    idx=int(np.argmax(score))
    p=int(indices[idx])
    strength=float(contrast[idx])
    if strength<18 or profile[p]<35:
        raise ValueError(f"{side} frame edge not verified (contrast={strength:.1f})")
    baseline=float(profile[outside[idx]])
    threshold=baseline+max(11,strength*.25)
    # 沿检测到的线向外定位边界，右边及下边均为半开区间。
    for _ in range(max(4,round(s*.010))):
        q=p+outward
        if not (0<=q<n) or profile[q]<threshold:
            break
        p=q
    return (p if outward<0 else p+1), round(strength,1)


def locate_frame(image, render=None):
    render = render or locate_render(image)
    expected = frame_guess(render)
    a=np.asarray(image.convert("RGB"))
    # 将 RGB 平均为亮度，再计算中央边缘区域的中位数。
    # 降低装饰、游戏物体、圆角及其他界面元素对边缘定位的影响。
    gray=a.mean(axis=2,dtype=np.float32)
    x,y,r,b=expected.tuple()
    s=(expected.width+expected.height)/2
    horizontal=np.median(gray[:,int(x+s*.20):int(r-s*.20)],axis=1)
    vertical=np.median(gray[int(y+s*.20):int(b-s*.20),:],axis=0)
    radius=max(10,round(s*.025))
    t,st=snap_side(horizontal,y,"top",radius,s)
    d,sd=snap_side(horizontal,b,"bottom",radius,s)
    l,sl=snap_side(vertical,x,"left",radius,s)
    rr,sr=snap_side(vertical,r,"right",radius,s)
    frame=Box(l,t,rr,d)
    if abs(frame.width/frame.height-1)>.025:
        raise ValueError(f"detected frame is not square: {frame}")
    if abs(frame.width/s-1)>.05 or abs(frame.height/s-1)>.05:
        raise ValueError("detected frame differs too much from expected size")
    if not (0<=l<rr<=image.width and 0<=t<d<=image.height):
        raise ValueError("detected frame outside image")
    return render,frame,{"left":sl,"right":sr,"top":st,"bottom":sd}


def get_regions(frame,mode="all"):
    groups={"common":COMMON,"menu":MENU,"game":GAME,"paused":PAUSED}
    group_names=list(groups) if mode=="all" else ["common",mode]
    return {name:frame.relative(norm) for g in group_names
            for name,norm in groups[g].items()}


def get_layout(image,mode="all",origin=(0,0),render_override=None):
    """识别小游戏外框并生成各 ROI 的图像坐标及屏幕坐标。"""
    render,frame,edge_scores=locate_frame(image,render_override)
    regions=get_regions(frame,mode)
    normalized={k:list(v) for g in [COMMON,MENU,GAME,PAUSED] for k,v in g.items()}
    def info(box):
        return {"image_xyxy":list(box.tuple()),
                "screen_xyxy":list(box.translate(*origin).tuple()),
                "screen_center":list(box.translate(*origin).center())}
    return {
        "image_size":[image.width,image.height],
        "screen_origin":list(origin),
        "render":info(render),
        "frame":info(frame),
        "frame_size":[frame.width,frame.height],
        "frame_to_render_height":frame.height/render.height,
        "edge_contrast":edge_scores,
        "mode":mode,
        "regions":{k:{"normalized_xyxy":normalized[k],**info(v)} for k,v in regions.items()},
        "keys":KEYS,
    }


def draw_overlay(image,layout,mode):
    out=image.convert("RGB").copy()
    draw=ImageDraw.Draw(out)
    font=ImageFont.load_default(size=max(12,round(layout["frame_size"][0]*.017)))
    def box(name,rect,color,width=2, label=True):
        x,y,r,b=rect
        draw.rectangle((x,y,r-1,b-1),outline=color,width=width)
        if label:
            # 标签绘制在方框内部，避免贴在外框上缘。
            text={"key_A":"A","key_D":"D","key_left":"LEFT","key_right":"RIGHT","key_space":"SPACE","left_wall":"L","right_wall":"R","ceiling_exit":"EXIT"}.get(name,name)
            bb=draw.textbbox((x+3,y+3),text,font=font)
            draw.rectangle((bb[0]-1,bb[1]-1,bb[2]+1,bb[3]+1),fill=(10,10,10))
            draw.text((x+3,y+3),text,fill=color,font=font)
    box("render",layout["render"]["image_xyxy"],"#8899aa")
    box("frame",layout["frame"]["image_xyxy"],"#00ff55",3)
    # all 模式输出完整区域数据，预览只绘制主要区域以减少遮挡。
    if mode=="all":
        names=["play","close","field","paddle_top_search","lives","level","score","resume","leave"]
    elif mode=="game":
        names=["field","left_wall","right_wall","ceiling_exit","brick_search",
               "lives","level","score","paddle_top_search","prompt_search","exit_hint_search","close"]
    else:
        names=list(layout["regions"])
    for name in names:
        rect=layout["regions"][name]["image_xyxy"]
        color=("#ffdd55" if name in MENU else "#ff80b0" if name in PAUSED else "#44d9ff")
        box(name,rect,color,label=name not in ("left_wall","right_wall","ceiling_exit","field"))
        if name in ("play","close","resume","leave"):
            x,y,r,b=rect; cx=(x+r)//2; cy=(y+b)//2
            draw.line((cx-6,cy,cx+6,cy), fill=color,width=2)
            draw.line((cx,cy-6,cx,cy+6),fill=color,width=2)
    for name,hit in layout.get("detections",{}).items():
        if hit is None:continue
        color={"paddle":"#33ff77","boot":"#ff4dff","exit_hint":"#ff832d"}[name]
        label=f"{name.upper()} {hit['image_center']}"
        box(label,hit["image_xyxy"],color,3,label=False)
        x,y,r,b=hit["image_xyxy"]
        tx=x
        ty=y-19 if name=="boot" else b+2
        tx=max(0,min(tx,out.width-int(draw.textlength(label,font=font))-5))
        ty=max(0,min(ty,out.height-20))
        bb=draw.textbbox((tx+2,ty+1),label,font=font)
        draw.rectangle((bb[0]-1,bb[1]-1,bb[2]+1,bb[3]+1),fill=(10,10,10))
        draw.text((tx+2,ty+1),label,fill=color,font=font)
        cx,cy=hit["image_center"]
        draw.line((cx-6,cy,cx+6,cy),fill=color,width=2)
        draw.line((cx,cy-6,cx,cy+6),fill=color,width=2)
    return out


# 基于颜色、连通域和时间关联识别目标，无需神经网络或游戏素材文件。
# 靴子主体支持旋转，青色拖尾作为独立的辅助特征。
CANONICAL_SIZE = 800


def _runs(mask):
    return [(int(a),int(b)) for a,b in true_runs(mask)]


def _components(mask, close=True):
    """使用连通域提取候选框；正常使用 OpenCV，缺少 OpenCV 时可用 SciPy 离线处理。"""
    try:
        import cv2
    except ImportError:
        from scipy import ndimage
        z=ndimage.binary_closing(mask,structure=np.ones((3,3))) if close else mask
        labels,n=ndimage.label(z,structure=np.ones((3,3)))
        counts=np.bincount(labels.ravel())
        return [(s[1].start,s[0].start,s[1].stop,s[0].stop,int(counts[i]))
                for i,s in enumerate(ndimage.find_objects(labels),1) if s is not None]
    z=np.ascontiguousarray(mask,dtype=np.uint8)
    if close:
        z=cv2.morphologyEx(z,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    _,_,stats,_=cv2.connectedComponentsWithStats(z,connectivity=8)
    return [(int(x),int(y),int(x+w),int(y+h),int(area))
            for x,y,w,h,area in stats[1:]]


def _detection(box, origin, confidence, source, **kwargs):
    """检测结果使用原始捕获图像的像素，而非归一化坐标。"""
    return {"image_xyxy":list(box.tuple()),
            "screen_xyxy":list(box.translate(*origin).tuple()),
            "image_center":list(box.center()),
            "screen_center":list(box.translate(*origin).center()),
            "confidence":round(float(confidence),3),
            "source":source,**kwargs}


def detect_paddle(image,layout):
    """在原始捕获分辨率下精确定位红色板车横梁。
    限制搜索高度，但不限制板车的横向移动位置。
    分别测量左右端点，而不是假设板车固定在中心。
    """
    frame=Box(*layout["frame"]["image_xyxy"])
    origin=tuple(layout["screen_origin"])
    region=frame.relative(GAME["paddle_top_search"])
    a=np.asarray(image.crop(region.tuple()).convert("RGB"),dtype=np.int16)
    r,g,b=a.transpose(2,0,1)
    red=(r>=120)&(r-g>=58)&(r-b>=58)&(g<r*.67)&(b<r*.68)
    counts=red.sum(axis=1)
    s=frame.width
    peak=int(counts.argmax())
    if counts[peak]<.055*s:
        return None
    rows=counts>=max(.045*s,.58*counts[peak])
    rr=next(((y0,y1) for y0,y1 in _runs(rows) if y0<=peak<y1),None)
    if rr is None or not (.006*s<=rr[1]-rr[0]<=.04*s):
        return None
    y0,y1=rr
    # 允许中央装饰造成的小间隙，排除其他无关的横向物体。
    support=red[y0:y1].sum(axis=0)>=max(2,round((y1-y0)*.28))
    xs=np.flatnonzero(support)
    if xs.size==0:return None
    breaks=np.flatnonzero(np.diff(xs)>max(4,round(.035*s)))+1
    groups=np.split(xs,breaks)
    group=max(groups,key=lambda t:len(t))
    l,rt=int(group[0]),int(group[-1])+1
    if not (.10*s<=rt-l<=.16*s):
        return None
    # 利用红色及铜色边缘（含端盖）细化板车横梁范围。
    # 寻找顶部边缘时排除中央装饰及直立的靴子。
    warm=(r>=75)&(r-g>=16)&(r-b>=25)
    mid=(l+rt)//2; half=rt-l
    flank=warm[:,l:rt].copy()
    cut=max(1,round(half*.20))
    flank[:,max(0,mid-l-cut):min(half,mid-l+cut)]=False
    railrows=flank.sum(axis=1)>=max(3,round(half*.32))
    edge_run=next(((q0,q1) for q0,q1 in _runs(railrows) if q0<=peak<q1),rr)
    top,bottom=edge_run
    if not (.012*s<=bottom-top<=.041*s):
        top,bottom=y0,y1
    x0=max(0,l-round(s*.008));x1=min(a.shape[1],rt+round(s*.008))
    caps=warm[top:bottom,x0:x1].sum(axis=0)>=max(2,round((bottom-top)*.22))
    xx=np.flatnonzero(caps)
    if xx.size:
        l=min(l,x0+int(xx[0]))
        rt=max(rt,x0+int(xx[-1])+1)
    top=max(0,top-max(1,round(.0015*s)))
    bottom=min(a.shape[0],bottom+max(1,round(.004*s)))
    box=Box(region.left+l,region.top+top,region.left+rt,region.top+bottom)
    if not (.105*s<=box.width<=.17*s):
        return None
    # 此处为视觉横梁边界，并非游戏引擎的实测碰撞矩形。
    return _detection(box,origin,min(.99,.75+float(counts[peak])/(.6*s)),
                      "red_rail",rail_width_px=box.width,rail_top_y=box.top,
                      rail_center_x=(box.left+box.right)/2,
                      normalized_center_x=round(((box.left+box.right)/2-frame.left)/s,6))


def _canonical(image,frame):
    # 统一缩放到 800 像素，可在不同 DPI 和分辨率下使用固定搜索区域。
    src=image.crop(frame.tuple()).convert("RGB")
    if src.size!=(CANONICAL_SIZE,CANONICAL_SIZE):
        try:
            import cv2
        except ImportError:
            src=src.resize((CANONICAL_SIZE,CANONICAL_SIZE),Image.Resampling.BILINEAR)
        else:
            return cv2.resize(np.asarray(src),(CANONICAL_SIZE,CANONICAL_SIZE),
                              interpolation=cv2.INTER_LINEAR)
    return np.asarray(src)


def _canonical_box(frame,box):
    return frame.relative(tuple(v/CANONICAL_SIZE for v in box))


def detect_exit_hint(canon,frame,origin):
    """识别顶部中央附近的红色 UP/GO 提示，避免将其误识别为靴子。
    仅遮蔽高饱和度红色像素，保留可能与图标重叠的靴子。
    """
    x0,y0,x1,y1=(round(v*CANONICAL_SIZE) for v in GAME["exit_hint_search"])
    p=canon[y0:y1,x0:x1].astype(np.int16)
    r,g,b=p.transpose(2,0,1)
    mask=(r>=135)&(g<=r*.32)&(b<=r*.35)&(r-g>=85)
    yy,xx=np.where(mask)
    if len(xx)<20:return None
    box=_canonical_box(frame,(x0+int(xx.min()),y0+int(yy.min()),
                              x0+int(xx.max())+1,y0+int(yy.max())+1))
    return _detection(box,origin,min(.99,.65+len(xx)/400),"red_UP_GO",
                      red_pixels=int(len(xx)))


class BootTracker:
    """基于旋转容忍的棕色主体与青色拖尾关联追踪靴子。
    时间关联使用 800 像素归一化坐标。
    只返回实际识别到的目标；预测位置不伪装成测量结果。
    """
    def __init__(self):
        self.position=None
        self.velocity=np.zeros(2,dtype=float)
        self.seen_ns=0
        self.prev_gray=None

    def reset(self):
        self.position=None;self.velocity[:]=0;self.seen_ns=0;self.prev_gray=None

    def detect(self,image,layout,timestamp,paddle):
        frame=Box(*layout["frame"]["image_xyxy"])
        origin=tuple(layout["screen_origin"])
        canon=_canonical(image,frame)
        hint=detect_exit_hint(canon,frame,origin)
        # 游戏区域不包含两侧装饰和顶部 HUD。
        # 仅在板车横梁以上寻找靴子，避免车身装饰或青色栏杆产生误检。
        x0,y0,x1=round(.176*800),round(.102*800),round(.824*800)
        if paddle:
            rail=(paddle["rail_top_y"]-frame.top)*800/frame.height
            cart_x=(paddle["rail_center_x"]-frame.left)*800/frame.width
        else:
            rail=.852*800;cart_x=None
        y1=min(700,max(y0+1,round(rail)+2))
        p=canon[y0:y1,x0:x1].astype(np.int16)
        r,g,b=p.transpose(2,0,1)
        # 棕色色域用于识别靴子主体；依靠通道比例和亮度限制。
        # 排除纯红 UP/GO 提示、箭头及高亮金色奖励砖块。
        brown=(r>=65)&(r<=205)&(g>=24)&(g<=140)&(b<=105)&(r-g>=24)&(g-b>=5)&(g>=r*.25)
        cyan=(b>=105)&(g>=90)&(b-r>=32)&(g-r>=28)&(b>=g*.85)
        if hint:
            # 只排除高饱和度的红色提示像素，不清空整个提示区域。
            # 靴子可能经过 UP/GO 图标前方，需要保留其中的有效主体像素。
            hx0,hy0,hx1,hy1=(round(v*800) for v in GAME["exit_hint_search"])
            yy,xx=np.ogrid[y0:y1,x0:x1]
            hint_pixels=(xx>=hx0)&(xx<hx1)&(yy>=hy0)&(yy<hy1)&(r>=135)&(g<=r*.32)&(b<=r*.35)&(r-g>=85)
            brown &= ~hint_pixels
        bright=(r>205)&(g>120)
        deep=(r<160)&(r>70)&(g<100)&(r>=g+30)&(g>=b+5)
        gray=((r+g+b)//3).astype(np.int16)
        motion=None
        if self.prev_gray is not None and self.prev_gray.shape==gray.shape:
            motion=np.abs(gray-self.prev_gray)>13
        self.prev_gray=gray
        elapsed=(timestamp-self.seen_ns)/1e9 if self.position is not None else 999.
        recent=self.position is not None and 0<=elapsed<=.30
        predicted=self.position+self.velocity*min(elapsed,.10) if recent else None
        gate=min(140,42+float(np.linalg.norm(self.velocity))*min(elapsed,.20)) if recent else 0
        options=[]

        def search(mask,strict=False):
            for l,t,rr,bb,area in _components(mask):
                w,h=rr-l,bb-t
                if not (14<=w<=54 and 15<=h<=54 and (105 if strict else 190)<=area<=1000):
                    continue
                fill=area/(w*h)
                if not (.22<=fill<=.97):
                    continue
                if max(w,h)/min(w,h)>2.5:
                    continue
                shape_slice=np.s_[t:bb,l:rr]
                dark=float(deep[shape_slice].mean())
                br=float(bright[shape_slice].mean())
                if dark<.15 or br>.32:
                    continue
                center=np.array([x0+(l+rr)/2,y0+(t+bb)/2])
                # 青色弧形拖尾是独立观测特征，不计入靴子的包围框。
                pad=11
                search_slice=np.s_[max(0,t-pad):min(p.shape[0],bb+pad),
                                   max(0,l-pad):min(p.shape[1],rr+pad)]
                trail=int(cyan[search_slice].sum())
                is_attached=(cart_x is not None and abs(center[0]-cart_x)<=15
                             and 0<=rail-center[1]<=33 and abs(rail-(y0+bb))<=8)
                dist=float(np.linalg.norm(center-predicted)) if recent else 999.
                moved=float(motion[shape_slice].mean()) if motion is not None else 0.
                if strict and trail<14:continue
                if trail<12 and not is_attached and not (recent and dist<=gate and moved>.055):
                    continue
                # 按棕色面积和色域、青色拖尾及历史位置进行综合评分。
                # 高亮砖块因缺少靴子特征而得到较低分数。
                expected=.5*abs(area-530)/530
                score=.43+.20*min(dark/.38,1)+.22*min(trail/32,1)-expected*.18-br*.30
                if recent:score+=.10*max(0.,1-dist/max(1.,gate))
                if is_attached:score+=.14
                if strict:score-=.14
                if trail<12 and not is_attached:score-=.12
                if score<.49:continue
                options.append((score,center,(x0+l,y0+t,x0+rr,y0+bb),trail,is_attached,strict))
        search(brown)
        # 缩小棕色阈值范围有助于将接触砖块的靴子与砖块分开。
        if not options or max(o[0] for o in options)<.70:
            search(brown & (r<=172)&(g<=112)&(b>8),True)
        if not options:
            if not recent:self.reset()
            return None,hint
        score,center,rect,trail,attached,strict=max(options,key=lambda o:o[0])
        if recent and .003<=elapsed<=.15 and not attached:
            v=(center-self.position)/elapsed
            if np.linalg.norm(v)<2500:
                self.velocity=.40*self.velocity+.60*v
            else:self.velocity[:]=0
        else:self.velocity[:]=0
        self.position=center;self.seen_ns=timestamp
        box=_canonical_box(frame,rect)
        result=_detection(box,origin,min(score,.99),
                          "brown+cyan" if trail>=12 else "brown+attached" if attached else "brown+history",
                          state="ATTACHED_OR_CONTACT" if attached else "IN_FLIGHT",
                          cyan_pixels=trail,partial_match=bool(strict),
                          normalized_center=[round(float(v)/800,6) for v in center],
                          velocity_canonical_px_s=[round(float(v),1) for v in self.velocity])
        return result,hint


def detect_dynamic(image,layout,tracker=None,timestamp=None):
    """返回实际检测到的板车、可见靴子及 UP/GO 提示；未检测到的目标为 None。"""
    tracker=tracker or BootTracker()
    timestamp=time.monotonic_ns() if timestamp is None else timestamp
    paddle=detect_paddle(image,layout)
    if paddle is None:
        # 菜单及暂停背景可能包含模糊的暖色形状和青色文字。
        # 必须找到有效的红色板车横梁，才报告游戏中的动态目标。
        tracker.reset()
        return {"paddle":None,"boot":None,"exit_hint":None}
    boot,hint=tracker.detect(image,layout,timestamp,paddle)
    return {"paddle":paddle,"boot":boot,"exit_hint":hint}



def _win32():
    """初始化 Windows API 签名与物理像素坐标环境。"""
    if os.name != "nt":
        raise RuntimeError("Window capture is Windows-only")
    from ctypes import wintypes as wt
    u, k, dwm = ctypes.windll.user32, ctypes.windll.kernel32, ctypes.windll.dwmapi
    try:
        u.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        u.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except (AttributeError, OSError):
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except (AttributeError, OSError):
            u.SetProcessDPIAware()

    u.GetClientRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
    u.GetWindowRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
    u.ClientToScreen.argtypes = [wt.HWND, ctypes.POINTER(wt.POINT)]
    u.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
    u.GetWindowThreadProcessId.restype = wt.DWORD
    for name in ("IsWindowVisible", "IsIconic", "IsWindow"):
        getattr(u, name).argtypes = [wt.HWND]
        getattr(u, name).restype = wt.BOOL
    k.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
    k.OpenProcess.restype = wt.HANDLE
    k.QueryFullProcessImageNameW.argtypes = [
        wt.HANDLE, wt.DWORD, wt.LPWSTR, ctypes.POINTER(wt.DWORD)
    ]
    k.QueryFullProcessImageNameW.restype = wt.BOOL
    k.CloseHandle.argtypes = [wt.HANDLE]
    dwm.DwmGetWindowAttribute.argtypes = [
        wt.HWND, wt.DWORD, ctypes.c_void_p, wt.DWORD
    ]
    dwm.DwmGetWindowAttribute.restype = ctypes.c_long
    return u,k,dwm,wt


def _client_box(hwnd, api):
    u,k,dwm,wt = api
    r, p = wt.RECT(), wt.POINT(0,0)
    if not (u.GetClientRect(hwnd,ctypes.byref(r)) and
            u.ClientToScreen(hwnd,ctypes.byref(p))):
        raise RuntimeError("Cannot read Dota window client rectangle")
    return Box(p.x,p.y,p.x+r.right-r.left,p.y+r.bottom-r.top)


def find_dota_window(exe="dota2.exe", pid=None, api=None):
    """筛选属于指定可执行文件、可见且未最小化的顶层窗口，选择面积最大的窗口。
    同时存在多个实例时可指定 PID。
    """
    api = api or _win32()
    u,k,dwm,wt = api
    callback_type = ctypes.WINFUNCTYPE(wt.BOOL,wt.HWND,wt.LPARAM)
    u.EnumWindows.argtypes = [callback_type,wt.LPARAM]
    u.EnumWindows.restype = wt.BOOL
    candidates = []
    minimized = []
    process_names = {}

    @callback_type
    def visit(hwnd, _):
        if not u.IsWindowVisible(hwnd):
            return True
        owner = wt.DWORD()
        u.GetWindowThreadProcessId(hwnd,ctypes.byref(owner))
        if not owner.value or (pid is not None and owner.value != pid):
            return True
        if owner.value not in process_names:
            handle = k.OpenProcess(0x1000,False,owner.value)  # QUERY_LIMITED_INFORMATION：仅查询进程基本信息
            name = ""
            if handle:
                try:
                    path = ctypes.create_unicode_buffer(32768)
                    n = wt.DWORD(len(path))
                    if k.QueryFullProcessImageNameW(handle,0,path,ctypes.byref(n)):
                        name = os.path.basename(path.value).casefold()
                finally:
                    k.CloseHandle(handle)
            process_names[owner.value] = name
        if process_names[owner.value] != exe.casefold():
            return True
        if u.IsIconic(hwnd):
            minimized.append(int(hwnd))
            return True
        try:
            box = _client_box(hwnd,api)
        except RuntimeError:
            return True
        if box.width>=320 and box.height>=320:
            candidates.append((box.width*box.height,int(hwnd),owner.value))
        return True

    if not u.EnumWindows(visit,0):
        raise RuntimeError("EnumWindows failed")
    if not candidates:
        if minimized:
            raise RuntimeError(f"{exe} is minimized; restore its window first (focus is not required)")
        raise RuntimeError(f"No capturable top-level window owned by {exe} found")
    _,hwnd,owner_pid = max(candidates)
    return hwnd,owner_pid


def _crop_wgc_client(rgb, hwnd, api):
    """WGC 捕获可能包含非客户区边框。
    根据原生窗口边界匹配截图坐标，之后裁剪到客户区。
    当帧尺寸和窗口几何信息不一致时，不猜测坐标映射。
    """
    u,k,dwm,wt=api
    if not u.IsWindow(hwnd) or u.IsIconic(hwnd):
        raise RuntimeError("Dota window closed or minimized")
    client=_client_box(hwnd,api)
    h,w=rgb.shape[:2]
    bounds=[]
    r=wt.RECT()
    if dwm.DwmGetWindowAttribute(hwnd,9,ctypes.byref(r),ctypes.sizeof(r))==0:
        bounds.append(Box(r.left,r.top,r.right,r.bottom))
    if u.GetWindowRect(hwnd,ctypes.byref(r)):
        bounds.append(Box(r.left,r.top,r.right,r.bottom))
    # 兼容无边框窗口及直接返回客户区的捕获后端。
    bounds.append(client)
    for box in bounds:
        if (box.width,box.height)!=(w,h):
            continue
        l,t=client.left-box.left,client.top-box.top
        r,b=client.right-box.left,client.bottom-box.top
        if 0<=l<r<=w and 0<=t<b<=h:
            return Image.fromarray(rgb[t:b,l:r]),(client.left,client.top)
    raise RuntimeError(f"WGC frame {w}x{h} does not match current window bounds; "
                       "retry after window resize completes")


class FrameTimeout(RuntimeError):
    """等待截止时间之前未获得新的可用捕获帧。"""


class DotaCapture:
    """持久化 WGC 捕获会话，绑定到 dota2.exe 所拥有的 HWND。
    回调仅保存最新帧，避免处理速度不足时旧帧排队。
    不依赖前台焦点，不采集整个桌面；read() 等待尚未处理的新帧。
    目标窗口不能最小化，并且游戏需要继续渲染。
    """
    def __init__(self, exe="dota2.exe", pid=None):
        self.api=_win32()
        self.exe=exe
        self.hwnd,self.pid=find_dota_window(exe,pid,self.api)
        self.condition=threading.Condition()
        self.latest=None
        self.seq=0
        self.last_read=0
        self.closed=False
        self.control=None
        self.capture=None

    def __enter__(self):
        try:
            from windows_capture import WindowsCapture
        except ImportError as e:
            raise RuntimeError("Install windows-capture==2.0.1 on Windows") from e
        try:
            self.capture=WindowsCapture(
                cursor_capture=False,
                draw_border=None,  # 遵循系统的窗口捕获指示边框策略。
                window_hwnd=self.hwnd
            )
        except TypeError as e:
            raise RuntimeError("Installed windows-capture lacks explicit HWND support; "
                               "upgrade to windows-capture==2.0.1") from e

        @self.capture.event
        def on_frame_arrived(frame, capture_control):
            # WGC 原始帧为 BGRA 格式；在回调返回前复制并转为 RGB。
            rgb=np.ascontiguousarray(frame.frame_buffer[:,:,:3][:,:,::-1])
            timestamp=time.monotonic_ns()
            with self.condition:
                self.seq+=1
                self.latest=(self.seq,timestamp,rgb)
                self.condition.notify_all()

        @self.capture.event
        def on_closed():
            with self.condition:
                self.closed=True
                self.condition.notify_all()

        self.control=self.capture.start_free_threaded()
        return self

    def read(self, timeout=5.0):
        deadline=time.monotonic()+timeout
        while True:
            with self.condition:
                remaining=deadline-time.monotonic()
                if remaining<=0:
                    raise FrameTimeout("No new WGC frame: Dota may be minimized, paused, "
                                       "not rendering in background, or capture unavailable")
                self.condition.wait_for(
                    lambda: self.closed or self.seq>self.last_read, timeout=remaining)
                if self.closed:
                    raise RuntimeError("Dota window capture closed")
                if self.seq<=self.last_read:
                    continue
                seq,timestamp,rgb=self.latest
                self.last_read=seq
            try:
                image,origin=_crop_wgc_client(rgb,self.hwnd,self.api)
            except RuntimeError:
                # 调整窗口大小时，系统几何信息可能先于 WGC 帧发生变化。
                # 宁可等待下一帧，也不输出错误的桌面坐标。
                if time.monotonic()>=deadline:
                    raise FrameTimeout("WGC frame geometry is changing or unusable")
                continue
            return image,origin,timestamp

    def __exit__(self,*exc):
        if self.control is not None:
            if not self.control.is_finished():
                self.control.stop()
            self.control.wait()
        self.control=None


def capture_dota(exe="dota2.exe", pid=None, timeout=5.0):
    """从指定进程所属的 HWND 捕获一帧，不改变窗口焦点。"""
    with DotaCapture(exe,pid) as session:
        image,origin,_timestamp=session.read(timeout)
        return image,origin


def update_origin(layout, origin):
    """窗口移动后更新绝对屏幕坐标，无需重新执行图像标定。"""
    if tuple(layout["screen_origin"])==tuple(origin):
        return
    layout["screen_origin"]=list(origin)
    for info in [layout["render"],layout["frame"],*layout["regions"].values(),
                 *[d for d in layout.get("detections",{}).values() if d is not None]]:
        box=Box(*info["image_xyxy"]).translate(*origin)
        info["screen_xyxy"]=list(box.tuple())
        info["screen_center"]=list(box.center())


def capture_info(session,timestamp):
    return {"backend":"WGC","pid":session.pid,"hwnd":session.hwnd,
            "exe":getattr(session,"exe","dota2.exe"),
            "timestamp_monotonic_ns":timestamp}


def save_debug_snapshot(image,layout,out,mode):
    out.mkdir(parents=True,exist_ok=True)
    (out/"layout.json").write_text(json.dumps(layout,indent=2),encoding="utf-8")
    draw_overlay(image,layout,mode).save(out/"preview.png")
    print("Saved:",out/"layout.json",out/"preview.png",flush=True)


def debug_view(cv2,image,layout,mode,lines,show_boxes=True,crop=False,
               max_width=1280,max_height=800):
    """生成紧凑的 BGR 调试预览，不修改原始捕获图像。"""
    HEADER=99
    if image is None:
        body=np.zeros((360,720,3),dtype=np.uint8)
        x0=y0=0
        scale=1.0
    else:
        x0,y0,x1,y1=0,0,image.width,image.height
        if crop and layout:
            x0,y0,x1,y1=layout["frame"]["image_xyxy"]
            pad=max(8,round((x1-x0)*.025))
            x0,y0=max(0,x0-pad),max(0,y0-pad)
            x1,y1=min(image.width,x1+pad),min(image.height,y1+pad)
        source=np.asarray(image.crop((x0,y0,x1,y1)))
        w,h=x1-x0,y1-y0
        scale=min(max_width/w,max_height/h,1.0)
        pw,ph=max(1,round(w*scale)),max(1,round(h*scale))
        body=cv2.cvtColor(source,cv2.COLOR_RGB2BGR)
        if (pw,ph)!=(w,h):
            body=cv2.resize(body,(pw,ph),interpolation=cv2.INTER_AREA)
    if image is not None and layout and show_boxes:
        def coord(x,y):
            return round((x-x0)*scale),round((y-y0)*scale)
        def rect(name,xyxy,color,thick=1,label=True):
            l,t,r,b=xyxy
            x,y=coord(l,t);xx,yy=coord(r-1,b-1)
            if xx<0 or yy<0 or x>=body.shape[1] or y>=body.shape[0]:
                return
            cv2.rectangle(body,(x,y),(xx,yy),color,thick)
            if label:
                x=max(0,x+2); y=max(13,y+13)
                size,_=cv2.getTextSize(name,cv2.FONT_HERSHEY_SIMPLEX,.38,1)
                cv2.rectangle(body,(x,y-size[1]-2),(x+size[0]+3,y+3),(18,18,18),-1)
                cv2.putText(body,name,(x+1,y),cv2.FONT_HERSHEY_SIMPLEX,.38,color,1,cv2.LINE_AA)
        rect("render",layout["render"]["image_xyxy"],(130,130,130))
        rect("frame",layout["frame"]["image_xyxy"],(60,240,60),2)
        names=list(layout["regions"])
        if mode=="game":
            names=[k for k in names if k not in ("boot_search","cart_search","aim_dot_search","hud")]
        if mode in ("all","game"):
            # 重叠的全宽搜索框只绘制边界，不显示标签。
            # 可用 B 键切换搜索区域的边框显示。
            quiet={"left_wall","right_wall","field","hud","ceiling_exit",
                   "boot_search","aim_dot_search","cart_search"}
            if mode=="all":
                names=[k for k in names if k in (
                    "play","close","field","left_wall","right_wall","paddle_top_search",
                    "lives","level","score","brick_search","resume","leave")]
        else:
            quiet=set()
        for name in names:
            color=(0,220,255) if name in MENU else (210,120,255) if name in PAUSED else (255,210,65)
            rect(name,layout["regions"][name]["image_xyxy"],color,label=name not in quiet)
    if image is not None and layout:
        for name,hit in layout.get("detections",{}).items():
            if hit is None:continue
            color={"paddle":(65,255,100),"boot":(255,75,255),"exit_hint":(20,150,255)}[name]
            l,t,r,b=hit["image_xyxy"]
            x,y=round((l-x0)*scale),round((t-y0)*scale)
            rr,bb=round((r-1-x0)*scale),round((b-1-y0)*scale)
            cv2.rectangle(body,(x,y),(rr,bb),color,2)
            cx,cy=hit["image_center"]
            cx,cy=round((cx-x0)*scale),round((cy-y0)*scale)
            cv2.line(body,(cx-6,cy),(cx+6,cy),color,1)
            cv2.line(body,(cx,cy-6),(cx,cy+6),color,1)
            label={"paddle":"PADDLE","boot":"BOOT","exit_hint":"UP/GO"}[name]
            if name=="paddle":
                label+=f" x={hit['rail_center_x']:.0f}"
                cv2.line(body,(x,y),(rr,y),color,2)
            elif name=="boot":
                label+=f" {hit['image_center'][0]},{hit['image_center'][1]}"
            size,_=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.50,1)
            lx=max(0,min(x,body.shape[1]-size[0]-5))
            ly=y-5 if name=="boot" and y>20 else min(body.shape[0]-3,bb+16)
            cv2.rectangle(body,(lx,ly-size[1]-3),(lx+size[0]+4,ly+3),(18,18,18),-1)
            cv2.putText(body,label,(lx+2,ly),cv2.FONT_HERSHEY_SIMPLEX,.50,color,1,cv2.LINE_AA)
    # 在游戏画面顶部单独保留状态栏，避免文字遮挡游戏内容。
    canvas=np.full((body.shape[0]+HEADER,max(720,body.shape[1]),3),22,dtype=np.uint8)
    canvas[HEADER:,:(body.shape[1])]=body
    for i,(line,color) in enumerate(lines[:4]):
        cv2.putText(canvas,line,(9,19+i*23),cv2.FONT_HERSHEY_SIMPLEX,
                    .48,color,1,cv2.LINE_AA)
    return canvas


def live_preview(session,args):
    """持续读取同一 WGC 会话的最新画面，并绘制已缓存的识别区域。"""
    try:
        import cv2
    except ImportError as e:
        raise RuntimeError("Install opencv-python for live preview") from e
    window="Dota 2 | Live ROI Debug"
    try:
        cv2.setNumThreads(1)  # 小型 ROI 运算使用单线程，降低并行调度开销。
        cv2.namedWindow(window,cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    except cv2.error as e:
        raise RuntimeError("OpenCV GUI unavailable; install opencv-python (not headless)") from e
    mode=args.mode
    image=layout=None
    origin=(0,0)
    timestamp=0
    show_boxes=True
    cropped=False
    force_calibrate=True
    tracker=BootTracker()
    detect_ms=0.0
    auto_saved=False
    last_calibration=0.0
    last_frame_at=time.monotonic()
    last_stats=last_frame_at
    last_seq=session.seq
    preview_count=0
    capture_fps=preview_fps=0.0
    status="Waiting for WGC frames..."
    first=True
    settings={ord("1"):"menu",ord("2"):"game",ord("3"):"paused",ord("4"):"all"}
    try:
        while True:
            received=False
            try:
                image,origin,timestamp=session.read(.04)
                last_frame_at=time.monotonic()
                received=True
            except FrameTimeout:
                pass
            now=time.monotonic()
            if image is not None:
                changed=layout is not None and layout["image_size"]!=list(image.size)
                if changed:
                    layout=None
                    tracker.reset()
                    force_calibrate=True
                # 窗口几何标定无需每帧重新执行。
                # 正常每两秒标定一次，缩放、切换模式或按 R 时立即标定。
                due=(now-last_calibration>=2.0 if layout else now-last_calibration>=.5)
                if received and (force_calibrate or due):
                    force_calibrate=False
                    last_calibration=now
                    try:
                        layout=get_layout(image,mode,origin)
                        status="ROI calibrated"
                    except ValueError as e:
                        layout=None
                        tracker.reset()
                        status="ROI not found: "+str(e)
                if layout is not None:
                    update_origin(layout,origin)
                    layout["capture"]=capture_info(session,timestamp)
                    if received and mode in ("game","all"):
                        tick=time.perf_counter()
                        layout["detections"]=detect_dynamic(image,layout,tracker,timestamp)
                        detect_ms=(time.perf_counter()-tick)*1000
                    elif mode not in ("game","all"):
                        layout.pop("detections",None)
                    if not auto_saved:
                        save_debug_snapshot(image,layout,args.out,mode)
                        auto_saved=True
            if now-last_stats>=1.0:
                capture_fps=(session.seq-last_seq)/(now-last_stats)
                preview_fps=preview_count/(now-last_stats)
                last_seq=session.seq
                preview_count=0
                last_stats=now
            age=now-last_frame_at
            stale=age>.5
            dims=f"{image.width}x{image.height}" if image else "--"
            line1=(f"WGC {capture_fps:5.1f} FPS | preview {preview_fps:5.1f} FPS | "
                   f"PID {session.pid} | {dims} | {mode.upper()}")
            line2=("NO NEW FRAME - last image is stale" if stale else status)
            if timestamp:
                line2+=f" | age {age*1000:.0f} ms"
            detections=layout.get("detections",{}) if layout else {}
            pd,bt,up=(detections.get(k) for k in ("paddle","boot","exit_hint"))
            ptxt=f"PADDLE x={pd['rail_center_x']:.0f} y={pd['rail_top_y']} w={pd['rail_width_px']}" if pd else "PADDLE --"
            btxt=f"BOOT {bt['image_center'][0]},{bt['image_center'][1]} {bt['state']}" if bt else "BOOT --"
            line3=f"{ptxt} | {btxt} | UP/GO {'ON' if up else '--'} | detect {detect_ms:.1f} ms"
            line4="1 Menu  2 Game  3 Pause  4 All  R Calibrate  B ROI  C Crop  S Save  Q/Esc Exit"
            canvas=debug_view(cv2,image,layout,mode,[
                (line1,(220,220,220)),
                (line2,(60,200,255) if stale or layout is None else (100,230,100)),
                (line3,(210,210,210)),
                (line4,(190,190,190))
            ],show_boxes,cropped,args.preview_width,args.preview_height)
            cv2.imshow(window,canvas)
            if first:
                cv2.resizeWindow(window,canvas.shape[1],canvas.shape[0])
                first=False
            preview_count+=int(received)
            key=cv2.waitKey(1)&0xff
            if key in (27,ord("q"),ord("Q")):
                break
            try:
                if cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:
                    break
            except cv2.error:
                break
            if key in settings:
                mode=settings[key]
                layout=None
                tracker.reset()
                force_calibrate=True
            elif key in (ord("r"),ord("R")):
                force_calibrate=True
            elif key in (ord("b"),ord("B")):
                show_boxes=not show_boxes
            elif key in (ord("c"),ord("C")):
                cropped=not cropped
            elif key in (ord("s"),ord("S")):
                if layout is not None and image is not None and not stale:
                    save_debug_snapshot(image,layout,args.out,mode)
                else:
                    print("No fresh calibrated frame to save",flush=True)
    finally:
        cv2.destroyAllWindows()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image",nargs="?",type=Path,help="game-window screenshot")
    parser.add_argument("--live",action="store_true",help="capture Dota window on Windows")
    parser.add_argument("--exe",default="dota2.exe",help="exact executable basename")
    parser.add_argument("--pid",type=int,help="optional PID if multiple instances exist")
    parser.add_argument("--timeout",type=float,default=5.0,help="wait for WGC frame in seconds")
    parser.add_argument("--mode",choices=["all","menu","game","paused"],default="all")
    parser.add_argument("--out",type=Path,default=Path("boot_roi_output"))
    parser.add_argument("--show",action="store_true",help="continuous live debug preview (image input: one annotated image)")
    parser.add_argument("--preview-width",type=int,default=1280,help="maximum preview image width")
    parser.add_argument("--preview-height",type=int,default=800,help="maximum preview image height")
    args=parser.parse_args()
    if bool(args.image)==args.live:
        parser.error("specify one screenshot path or --live")
    if args.preview_width<320 or args.preview_height<240:
        parser.error("preview dimensions must be at least 320x240")
    try:
        if args.live:
            with DotaCapture(args.exe,args.pid) as session:
                print(f"Locked {args.exe}: PID={session.pid}, HWND=0x{session.hwnd:X}",flush=True)
                if args.show:
                    live_preview(session,args)
                    return
                im,origin,timestamp=session.read(args.timeout)
        else:
            im=Image.open(args.image).convert("RGB");origin=(0,0)
        layout=get_layout(im,args.mode,origin)
        if args.mode in ("game","all"):
            layout["detections"]=detect_dynamic(im,layout,timestamp=timestamp if args.live else None)
        if args.live:
            layout["capture"]=capture_info(session,timestamp)
        args.out.mkdir(parents=True,exist_ok=True)
        (args.out/"layout.json").write_text(json.dumps(layout,indent=2),encoding="utf-8")
        overlay=draw_overlay(im,layout,args.mode)
        overlay.save(args.out/"preview.png")
        print(json.dumps(layout,indent=2))
        print("Saved:",args.out/"layout.json",args.out/"preview.png")
        if args.show: overlay.show()
    except (ValueError,RuntimeError,OSError) as e:
        parser.exit(2,f"Calibration failed: {e}\n")

if __name__=="__main__":
    main()
