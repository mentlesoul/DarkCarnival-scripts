"""破牢之靴自动控制模块。

实时读取 boot_roi 的窗口截图与目标识别结果，估计靴子运动并控制板车。
默认仅观察和计算；使用 --run 开启输入能力，再用全局 F8 启停。
Windows 运行示例：
    python boot_agent.py --run --auto-play
离线逻辑测试：
    python boot_agent.py --self-test
仅使用正常的键盘和鼠标输入，不读取游戏内存、不修改游戏进程。
"""
from __future__ import annotations

import argparse
import csv
import ctypes as C
import math
import os
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import boot_roi as roi

# 统一外框坐标系及左右可反弹的场地边界。
SIZE = 800.0
LEFT, RIGHT = 0.176 * SIZE, 0.824 * SIZE


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def reflect(x, lo, hi):
    """通过周期折叠计算水平坐标在两侧墙壁之间反弹后的实际位置。"""
    span = hi - lo
    if span <= 0:
        raise ValueError("invalid wall bounds")
    return lo + span - abs((x-lo) % (2*span) - span)


def prompt_state(canon):
    """先定位浅色 U 形空格图标，再检查旁边的文字和按键背景。
    锁车和瞄准提示整体宽度不同，居中后图标的横坐标也不同。
    全部使用 800×800 归一化坐标，无需 OCR；按简体中文界面标定。
    提示缺失或结果不明确时返回 None。
    """
    q = canon[485:525, 315:480].astype(np.int16)
    r, g, b = q.transpose(2, 0, 1)
    pale = (r > 140) & (g > 140) & (b > 115) & (q.max(2)-q.min(2) < 48)
    text = (r > 125) & (g > 100) & (b > 65) & (r >= b-15) & (g >= b-18)
    hits = {}
    for state, x0, x1 in (("LOCK", 333, 346), ("AIM", 350, 364)):
        best = 0.
        # 使用滑动窗口批量检查按键图标，减少逐帧识别中的 Python 循环开销。
        # 图标的上部两端应较亮、底部应连续，内部和上方应较暗。
        # 先筛出符合形状的候选位置，再检查周围文字和按键背景。
        xs=slice(x0-315,x1-315)
        a=np.lib.stride_tricks.sliding_window_view(pale,(5,12))[15:23,xs]
        tips=(a[...,:4,:2].sum((-1,-2))+a[...,:4,-2:].sum((-1,-2)))/16
        bar=a[...,3:,:].sum(-1).max(-1)/12
        inside=a[...,:3,2:-2].mean((-1,-2))
        above=np.lib.stride_tricks.sliding_window_view(pale,(3,12))[12:20,xs].mean((-1,-2))
        candidates=(tips>=.35)&(bar>=.75)&(inside<=.35)&(above<=.30)
        for iy,ix in np.argwhere(candidates):
            y,x=int(iy)+500,int(ix)+x0
            # 按键右侧应有文字，借此排除孤立的砖块纹理。
            tx=x+26-315
            label=text[y-489:y-485+12,tx:min(tx+80,165)]
            if label.size==0 or label.sum()<60:
                continue
            key=q[y-487:y-485+8,x-318:x-315+15]
            if key.mean()>145:
                continue
            best=max(best,float(tips[iy,ix]+bar[iy,ix]-inside[iy,ix]-above[iy,ix]))
        if best >= 1.10:
            hits[state] = best
    if len(hits) == 1:
        return next(iter(hits))
    if len(hits) == 2 and abs(hits["LOCK"]-hits["AIM"]) > .32:
        return max(hits, key=hits.get)
    return None


def looks_like_menu(c):
    """使用开始菜单的颜色及布局特征进行保守识别。
    仅在连续确认菜单且显式启用自动开始后才允许点击。
    """
    def region(x,y,w,h):
        return c[y:y+h,x:x+w].astype(np.int16)
    def warm(a):
        r,g,b=a.transpose(2,0,1)
        return int(((r>140)&(g>120)&(b>70)&(r>=g)&(g>=b)).sum())
    play, title, side = region(375,675,50,22), region(330,110,140,54), region(10,200,80,100)
    pm, tm = play.mean((0,1)), title.mean((0,1))
    return (50<pm[0]<90 and 45<pm[1]<80 and 50<pm[2]<90
            and tm[2]-tm[0]>12 and 35<tm[0]<75
            and 50<warm(play)<220 and 130<warm(title)<420
            and float((side.max(2)-side.min(2)).mean())<5
            and float(side.mean())<55)


class Motion:
    """基于真实采样时间的速度估计，并自适应运动方向变化。
    重复坐标不直接视为碰撞；跳变过大或测量中断时重置估计，
    不使用失效的历史速度继续外推。
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.p = None
        self.t = 0.
        self.v = None
        self.last_raw = None
        self.samples = 0

    def update(self, p, t):
        p = np.asarray(p, dtype=float)
        if self.p is None:
            self.p, self.t = p, t
            return None
        dt = t-self.t
        if dt <= 0:
            return self.v
        if dt > .20:
            self.reset()
            self.p, self.t = p, t
            return None
        delta = p-self.p
        # 靴子旋转会引起质心轻微抖动；短时间内忽略近乎重复的位置。
        # 超过时间限制后仍更新测量，避免一直沿用过期速度。
        if np.linalg.norm(delta) < .8 and dt < .09:
            return self.v
        raw = delta/dt
        self.p, self.t = p, t
        if np.linalg.norm(raw) > 2600:
            self.v = self.last_raw = None
            self.samples = 0
            return None
        if self.v is None:
            self.v = raw
            self.samples = 1
        else:
            # 检测到明显反向时提高新速度的权重，快速响应墙壁或砖块反弹。
            # 避免把碰撞前后方向相反的速度长期平均。
            old = self.v
            turn = (np.dot(raw,old) < .40*np.linalg.norm(raw)*np.linalg.norm(old)
                    or any(a*b<0 and abs(a)>90 and abs(b)>90 for a,b in zip(raw,old)))
            a = .92 if turn else .58
            self.v = (1-a)*old+a*raw
            self.samples += 1
        self.last_raw = raw
        return self.v


@dataclass
class Decision:
    """单帧控制决策：方向键、空格、鼠标及轨迹预测结果。"""
    state: str
    key: str = ""
    space: bool = False
    click: bool = False
    target: float | None = None
    landing: float | None = None
    eta: float | None = None
    vx: float | None = None
    vy: float | None = None
    note: str = ""


class Policy:
    """发射状态互锁、运动估计与板车落点控制策略。"""
    def __init__(self, args):
        self.args = args
        self.reset()

    def reset(self):
        self.ball = Motion()
        self.cart = Motion()
        self.confirmed_prompt = None
        self.prompt_count = 0
        self.last_space = -1e9
        self.sent_prompt = None
        self.last_seen = 0.
        self.last_key = ""
        self.menu_count = 0
        self.menu_clicked = False
        self.launch_count = 0
        self.flight_frames = 0
        self.phase = "UNKNOWN"    # 阶段：未知 / 发射准备 / 飞行
        self.space_attempts = 0
        self.rail_frames = 0
        self.contact_frames = 0

    def reset_observations(self):
        """窗口焦点或捕获几何发生变化时，重置不再可靠的运动和观测数据。
        保留已发送的空格、发射阶段、菜单点击标记及发射次数。
        """
        self.ball.reset()
        self.cart.reset()
        self.last_key = ""
        self.confirmed_prompt = None
        self.prompt_count = 0
        self.flight_frames = 0
        self.rail_frames = 0
        self.contact_frames = 0

    def acknowledge_space(self, prompt, t):
        """只有 SendInput 接受空格按下事件之后才更新已发射状态。"""
        if prompt not in ("LOCK", "AIM"):
            return
        if self.sent_prompt != prompt:
            self.space_attempts = 0
            if prompt == "AIM":
                self.launch_count += 1
        self.sent_prompt = prompt
        self.space_attempts += 1
        self.last_space = t

    def direction(self, target, x, vp, eta=None):
        # 根据板车速度补偿画面捕获与按键执行之间的延迟。
        horizon = min(self.args.latency_ms/1000, eta) if eta is not None else self.args.latency_ms/1000
        lead = clamp(vp*horizon, -30, 30)
        err = target - x - lead
        dead = self.args.deadband
        if self.last_key == "a" and err < -dead*.55:
            k = "a"
        elif self.last_key == "d" and err > dead*.55:
            k = "d"
        else:
            k = "a" if err < -dead else "d" if err > dead else ""
        self.last_key = k
        return k

    def step(self, t, paddle, boot, prompt, menu, rail, width, enabled):
        """所有轨迹计算均使用 800×800 的归一化坐标。
        enabled 表示当前帧允许向游戏发送实际输入。
        """
        if not paddle:
            self.reset_observations()
            self.menu_count = self.menu_count+1 if menu else 0
            click = bool(enabled and self.args.auto_play and self.menu_count>=4 and not self.menu_clicked)
            if click:
                self.menu_clicked = True
            return Decision("MENU" if menu else "WAIT / PAUSE / END", click=click,
                            note="waiting for active cart")
        self.menu_count = 0
        self.menu_clicked = True
        # 每次启用只自动点击一次开始按钮；游戏结束后不会自动重新开始。
        x = paddle["normalized_center_x"]*SIZE
        cv = self.cart.update([x,0], t)
        vp = float(cv[0]) if cv is not None and abs(cv[0]) < 1400 else 0.
        reliable = boot is not None and boot["confidence"] >= self.args.min_confidence
        bx,by = (v*SIZE for v in boot["normalized_center"]) if reliable else (None,None)
        near_rail = bool(reliable and abs(bx-x)<=27 and -3 <= rail-by <= 43)
        attached = bool(near_rail and boot["state"]=="ATTACHED_OR_CONTACT")
        if reliable:
            self.last_seen = t

        # 发射提示优先于飞行追踪，即使靴子暂时漏检或追踪目标有误。
        # 出现锁车或瞄准提示的首帧就释放方向键，清空旧速度。
        # 发射阶段不强制居中，也不改变游戏提供的初始角度。
        if prompt in ("LOCK", "AIM"):
            self.phase = "PREFLIGHT"
            self.ball.reset()
            self.last_key = ""
            self.flight_frames = 0
            self.contact_frames = 0
            if prompt == self.confirmed_prompt:
                self.prompt_count += 1
            else:
                self.confirmed_prompt, self.prompt_count = prompt, 1
                self.rail_frames = 0
            # 需要本轮提示期间实际观察到靴子位于车附近。
            # 允许一帧漏检，但不能使用上轮远处靴子的历史坐标。
            if near_rail:
                self.rail_frames = 2
            else:
                self.rail_frames = max(0,self.rail_frames-1)
            if self.prompt_count < 2 or not self.rail_frames:
                return Decision("VERIFY "+prompt, note="release A/D; verify prompt and boot on cart")

            # 在板车当前位置锁车，并沿游戏默认角度发射。
            # 两次空格之间必须确认 LOCK 到 AIM 的提示切换。
            # 不盲目连续发送两次空格。
            changed = prompt != self.sent_prompt
            retry = (not changed and self.space_attempts < 3 and
                     self.prompt_count >= 4 and t-self.last_space >= .65)
            if (changed or retry) and t-self.last_space >= .16:
                return Decision(prompt, space=True,
                                note=("retry " if retry else "")+
                                ("lock cart in place" if prompt=="LOCK" else "launch initial angle"))
            return Decision(prompt, note="wait for prompt transition" if self.space_attempts < 3
                            else "Space retry limit; F8 re-arm if prompt persists")

        self.prompt_count = 0
        self.confirmed_prompt = None
        self.rail_frames = 0
        if not reliable:
            self.flight_frames = 0
            self.contact_frames = 0
            self.last_key = ""
            if self.phase != "FLIGHT" or t-self.last_seen>.12:
                self.ball.reset()
            return Decision("WAIT LAUNCH" if self.phase=="PREFLIGHT" else "NO BOOT",
                            note="release A/D; wait for reliable detection")

        # 贴近板车中心的几何位置也可作为接触证据。
        # 即使靴子状态偶尔被误判为 IN_FLIGHT，也不应追逐静止靴子。
        centered_contact = bool(near_rail and abs(bx-x)<=12 and 4<=rail-by<=33)
        if attached or centered_contact or (near_rail and self.phase != "FLIGHT"):
            # 靴子贴在板车上时停止移动，不把它当成飞行目标。
            # 正常反弹的接触帧也释放方向键，并清除碰撞前的速度。
            # 下一次飞行测量重新建立运动估计。
            self.last_key = ""
            self.ball.reset()
            self.flight_frames = 0
            self.contact_frames += 1
            if self.contact_frames >= 2:
                self.phase = "PREFLIGHT"
            return Decision("ATTACHED / CONTACT", note="release A/D; wait for launch or rebound")
        self.contact_frames = 0

        # 已锁车但未确认瞄准时禁止所有方向控制。
        # 即使砖块被误识别成移动靴子，也等待瞄准提示。
        if self.phase == "PREFLIGHT" and self.sent_prompt == "LOCK":
            self.last_key = ""
            self.ball.reset()
            self.flight_frames = 0
            return Decision("WAIT AIM", note="lock confirmed; wait for aim prompt; no A/D")

        # 发射提示偶尔漏检时仍保持发射阶段，不恢复瞄准方向控制。
        # 只有靴子离开板车且连续两次有效观测到实际运动，才进入飞行阶段。
        # 排除单帧误检以及静止位置的重复画面。
        if self.phase != "FLIGHT":
            if boot["state"]!="IN_FLIGHT" or rail-by <= 43:
                self.ball.reset()
                self.flight_frames = 0
                self.last_key = ""
                return Decision("WAIT LAUNCH", note="release A/D; wait for flight away from cart")
            old = None if self.ball.p is None else self.ball.p.copy()
            v = self.ball.update([bx,by], t)
            if old is None:
                self.flight_frames = 1
            elif np.linalg.norm(np.asarray([bx,by])-old) >= 2.0 and v is not None:
                self.flight_frames += 1
            if self.flight_frames < 2:
                self.last_key = ""
                return Decision("ACQUIRE FLIGHT", note="confirm moving airborne boot; no A/D")
            self.phase = "FLIGHT"
            self.sent_prompt = None
            self.space_attempts = 0
        else:
            v = self.ball.update([bx,by], t)
        radius = self.args.radius
        lo,hi = LEFT+radius, RIGHT-radius
        cart_lo,cart_hi = LEFT+width/2, RIGHT-width/2
        landing = eta = None
        if v is None:
            vx=vy=None
            target=bx
            phase="ACQUIRE"
        else:
            vx,vy = map(float,v)
            # 下落时预测靴子到达板车高度的交点，而非单纯跟随当前坐标。
            # 每次获得新测量后重新计算落点。
            if vy > 35 and by < rail-radius+8:
                eta = max(0., (rail-radius-by)/vy)
                if eta <= 2.5:
                    landing = reflect(bx+vx*eta,lo,hi)
                    # 靴子较高时可能先撞到砖块，远期直线预测不一定成立。
                    # 此时降低远期落点权重，优先采用短时间轨迹。
                    weight = clamp((.85-eta)/.45, .10, 1.)
                    if by > rail-130:
                        weight = max(weight,.85)
                    target = (1-weight)*reflect(bx+vx*min(eta,.22),lo,hi)+weight*landing
                    phase="INTERCEPT"
                else:
                    target=reflect(bx+vx*.16,lo,hi)
                    phase="TRACK"
            else:
                target=reflect(bx+vx*.14,lo,hi)
                phase="TRACK"
        target=clamp(target,cart_lo,cart_hi)
        key=self.direction(target,x,vp,eta)
        return Decision(phase,key=key,target=target,landing=landing,eta=eta,
                        vx=vx,vy=vy,note="wall-only ray; replanned each frame")


class GlobalHotkeys:
    """使用 Win32 RegisterHotKey 和独立消息线程接收全局快捷键。
    控制循环读取快捷键队列后再执行输入，不依赖窗口焦点或截图频率。
    不安装键盘钩子，也不读取无关按键。
    """
    def __init__(self):
        self.commands = queue.SimpleQueue()
        self.ready = threading.Event()
        self.stop_requested = threading.Event()
        self.error = None
        self.thread_id = 0
        self.thread = None

    def __enter__(self):
        self.thread = threading.Thread(target=self._listen, name="BootGlobalHotkeys",
                                       daemon=True)
        self.thread.start()
        if not self.ready.wait(3):
            self.__exit__(None,None,None)
            raise RuntimeError("Global hotkey listener did not start")
        if self.error:
            self.__exit__(None,None,None)
            raise RuntimeError(str(self.error))
        return self

    def _listen(self):
        from ctypes import wintypes as W
        registered = []
        u = None
        try:
            u = C.WinDLL("user32",use_last_error=True)
            k = C.WinDLL("kernel32",use_last_error=True)
            # 保留 MSG 结构体末尾的 DWORD 字段，兼容 32 位 Python。
            class MSG(C.Structure):
                _fields_=[("hwnd",W.HWND),("message",W.UINT),
                          ("wParam",W.WPARAM),("lParam",W.LPARAM),
                          ("time",W.DWORD),("pt",W.POINT),("lPrivate",W.DWORD)]
            u.RegisterHotKey.argtypes = [W.HWND,C.c_int,W.UINT,W.UINT]
            u.RegisterHotKey.restype = W.BOOL
            u.UnregisterHotKey.argtypes = [W.HWND,C.c_int]
            u.UnregisterHotKey.restype = W.BOOL
            u.PeekMessageW.argtypes = [C.POINTER(MSG),W.HWND,W.UINT,W.UINT,W.UINT]
            u.PeekMessageW.restype = W.BOOL
            u.GetMessageW.argtypes = [C.POINTER(MSG),W.HWND,W.UINT,W.UINT]
            u.GetMessageW.restype = C.c_int
            k.GetCurrentThreadId.restype = W.DWORD
            msg = MSG()
            # 先创建线程消息队列，再对外记录其线程 ID。
            u.PeekMessageW(C.byref(msg),None,0,0,0)
            self.thread_id = k.GetCurrentThreadId()
            for ident,vk in ((1,0x77),(2,0x79)):  # F8 切换控制状态，F10 退出
                if not u.RegisterHotKey(None,ident,0x4000,vk):  # MOD_NOREPEAT：长按不会重复触发
                    raise OSError(C.get_last_error(),
                                  f"Cannot register global F{8 if ident==1 else 10}; close conflicting software")
                registered.append(ident)
            self.ready.set()
            while True:
                result = u.GetMessageW(C.byref(msg),None,0,0)
                if result == 0:
                    break  # WM_QUIT：退出消息循环
                if result < 0:
                    raise OSError(C.get_last_error(),"Global hotkey message loop failed")
                if msg.message == 0x0312:  # WM_HOTKEY：全局快捷键事件
                    if msg.wParam == 1:
                        self.commands.put("toggle")
                    elif msg.wParam == 2:
                        self.stop_requested.set()
                        self.commands.put("stop")
        except BaseException as exc:
            self.error = exc
            self.stop_requested.set()
        finally:
            if u is not None:
                for ident in registered:
                    u.UnregisterHotKey(None,ident)
            self.ready.set()

    def drain(self):
        actions = []
        while True:
            try:
                actions.append(self.commands.get_nowait())
            except queue.Empty:
                return actions

    def __exit__(self,*_):
        if self.thread and self.thread.is_alive() and self.thread_id:
            from ctypes import wintypes as W
            u = C.WinDLL("user32",use_last_error=True)
            u.PostThreadMessageW.argtypes = [W.DWORD,W.UINT,W.WPARAM,W.LPARAM]
            u.PostThreadMessageW.restype = W.BOOL
            u.PostThreadMessageW(self.thread_id,0x0012,0,0)  # WM_QUIT：通知消息线程退出
            self.thread.join(timeout=1.)


class Keyboard:
    """通过 Win32 SendInput 发送键盘/鼠标事件；仅在目标 HWND 位于前台时按下游戏按键。"""
    def __init__(self, session, arrows=False):
        self.u,self.hw = session.api[0],session.hwnd
        from ctypes import wintypes as W
        self.u.GetForegroundWindow.restype = W.HWND

        class KEYBDINPUT(C.Structure):
            _fields_=[("wVk",W.WORD),("wScan",W.WORD),("dwFlags",W.DWORD),
                      ("time",W.DWORD),("dwExtraInfo",C.c_size_t)]
        class MOUSEINPUT(C.Structure):
            _fields_=[("dx",W.LONG),("dy",W.LONG),("mouseData",W.DWORD),
                      ("dwFlags",W.DWORD),("time",W.DWORD),("dwExtraInfo",C.c_size_t)]
        class HARDWAREINPUT(C.Structure):
            _fields_=[("uMsg",W.DWORD),("wParamL",W.WORD),("wParamH",W.WORD)]
        class UNION(C.Union):
            _fields_=[("ki",KEYBDINPUT),("mi",MOUSEINPUT),("hi",HARDWAREINPUT)]
        class INPUT(C.Structure):
            _anonymous_=("u",)
            _fields_=[("type",W.DWORD),("u",UNION)]
        self.INPUT,self.KI,self.MI = INPUT,KEYBDINPUT,MOUSEINPUT
        self.u.SendInput.argtypes=[W.UINT,C.POINTER(INPUT),C.c_int]
        self.u.SendInput.restype=W.UINT
        self.u.SetCursorPos.argtypes=[C.c_int,C.c_int]
        self.codes={"a":(0x4B,True) if arrows else (0x1E,False),
                    "d":(0x4D,True) if arrows else (0x20,False),
                    "space":(0x39,False)}
        self.held=set()
        self.space_until=0.

    def focused(self):
        return self.u.GetForegroundWindow()==self.hw

    def send(self, key, down):
        if down and not self.focused():
            return False
        if down == (key in self.held):
            return True
        scan,extended=self.codes[key]
        event=self.INPUT()
        event.type=1
        event.ki=self.KI(0,scan,0x8 | (0x1 if extended else 0) | (0 if down else 0x2),0,0)
        if self.u.SendInput(1,C.byref(event),C.sizeof(event))!=1:
            raise OSError("SendInput rejected (possible privilege/focus mismatch)")
        if down:self.held.add(key)
        else:self.held.discard(key)
        return True

    def release(self):
        # 失去焦点时仍释放已按下的键，避免方向键保持按下状态。
        for key in tuple(self.held):
            self.send(key,False)
        self.space_until=0.

    def apply(self, decision, now, click_pos=None):
        if not self.focused():
            self.release()
            return False
        space_sent = False
        if "space" in self.held and now>=self.space_until:
            self.send("space",False)
        for key in ("a","d"):
            if key!=decision.key:self.send(key,False)
        if decision.key:
            self.send(decision.key,True)
        if decision.space and "space" not in self.held:
            if self.send("space",True):
                self.space_until=now+.055
                space_sent = True
        if decision.click and click_pos and self.focused():
            if not self.u.SetCursorPos(*map(int,click_pos)):
                raise OSError("Cannot position cursor on Play")
            if not self.focused():return space_sent
            events=(self.INPUT*2)()
            for i,flags in enumerate((0x2,0x4)):
                events[i].type=0
                events[i].mi=self.MI(0,0,0,flags,0,0)
            if self.u.SendInput(2,events,C.sizeof(self.INPUT))!=2:
                raise OSError("Play click rejected")
        return space_sent


def overlay(image,frame,decision,rail):
    if decision.target is None:return image
    out=image.copy()
    draw=ImageDraw.Draw(out)
    def xy(x,y):
        return (round(frame.left+x*frame.width/SIZE),round(frame.top+y*frame.height/SIZE))
    a=xy(decision.target,rail-58); b=xy(decision.target,rail+17)
    draw.line([a,b],fill=(90,255,90),width=2)
    draw.text((a[0]+4,a[1]-12),"TARGET",fill=(90,255,90))
    if decision.landing is not None:
        pt=xy(decision.landing,rail)
        draw.ellipse((pt[0]-5,pt[1]-5,pt[0]+5,pt[1]+5),outline=(255,220,20),width=2)
    return out


def run(args):
    """建立捕获与快捷键会话，执行逐帧识别、决策、输入和日志记录。"""
    import cv2
    cv2.setNumThreads(1)
    if os.name!="nt":raise RuntimeError("Live WGC and SendInput require Windows")
    out=Path(args.csv) if args.csv else None
    if out:out.parent.mkdir(parents=True,exist_ok=True)
    fp=out.open("w",newline="",encoding="utf-8") if out else None
    fields=["t","frame_age_ms","state","prompt","phase","armed","focused","input_enabled","paddle_x","boot_x","boot_y",
            "confidence","vx","vy","target","landing","eta","key","space","space_sent","space_attempts","click","up_go"]
    log=csv.DictWriter(fp,fieldnames=fields) if fp else None
    if log:log.writeheader()
    title="Boot Agent - F8 arm / F10 stop / Q exit"
    try:
        with roi.DotaCapture(args.exe,args.pid) as session, GlobalHotkeys() as hotkeys:
            kb=Keyboard(session,args.arrows)
            tracker=roi.BootTracker()
            policy=Policy(args)
            layout=None; image=None; frame=None
            armed=False; want_exit=False; good_frames=0
            last_cal=last_preview=last_flush=0.
            last_tick=0.; fps=0.
            print("Capture locked to PID",session.pid,"HWND",session.hwnd)
            print("Global F8: arm/pause from any window | Global F10: emergency exit")
            print("Background: armed but no keys sent; resume automatically when Dota is foreground.")
            print("INPUT ENABLED mode (initially disarmed)" if args.run else "DRY RUN: no injected input")
            if not args.auto_play:print("Click Play yourself; then verified prompts are automatic when armed.")
            if not args.no_preview:cv2.namedWindow(title,cv2.WINDOW_NORMAL)
            last_focus = kb.focused()

            def controls():
                nonlocal armed,want_exit,good_frames,last_focus
                commands = hotkeys.drain()
                if hotkeys.error:
                    kb.release()
                    raise RuntimeError(str(hotkeys.error))
                if hotkeys.stop_requested.is_set() or "stop" in commands:
                    armed=False;want_exit=True;kb.release()
                    return False
                for command in commands:
                    if command=="toggle" and args.run:
                        armed=not armed
                        kb.release();policy.reset();tracker.reset()
                        good_frames=0
                        print("ARMED" if armed else "PAUSED")
                focused=kb.focused()
                if focused != last_focus:
                    # 允许在其他程序处于前台时通过 F8 启用控制。
                    # 只有 Dota 窗口在前台时才发送游戏按键。
                    kb.release();policy.reset_observations();tracker.reset()
                    good_frames=0
                    if armed:
                        print("Dota foreground: resuming" if focused
                              else "ARMED / WAITING FOR DOTA FOCUS")
                    last_focus=focused
                return focused

            try:
                while not want_exit:
                    now=time.monotonic()
                    controls()
                    if want_exit:break
                    if "space" in kb.held and now>=kb.space_until:kb.send("space",False)
                    try:
                        image,origin,ts=session.read(timeout=.055)
                    except roi.FrameTimeout:
                        controls()
                        if want_exit:break
                        kb.release()
                        good_frames=0
                        policy.reset_observations()
                        if not args.no_preview and cv2.waitKey(1)&0xff in (27,ord("q")):break
                        continue
                    controls()
                    if want_exit:break
                    now=time.monotonic()
                    if layout is None or list(image.size)!=layout["image_size"] or now-last_cal>3.0:
                        previous=frame
                        try:
                            fresh=roi.get_layout(image,"all",origin)
                            frame=roi.Box(*fresh["frame"]["image_xyxy"])
                            layout=fresh
                            last_cal=now
                            if previous!=frame:
                                tracker.reset();policy.reset_observations()
                                good_frames=0;kb.release()
                        except (ValueError,RuntimeError):
                            layout=None;frame=None;good_frames=0;kb.release()
                            if not args.no_preview:
                                cv2.imshow(title,roi.debug_view(cv2,image,None,"game",
                                    [("ROI not calibrated", (50,80,255)),("Open the minigame.",(200,200,200))]))
                                if cv2.waitKey(1)&0xff in (27,ord("q")):break
                            continue
                    else:
                        roi.update_origin(layout,origin)
                    dyn=roi.detect_dynamic(image,layout,tracker,ts)
                    layout["detections"]=dyn
                    paddle,boot=dyn["paddle"],dyn["boot"]
                    rail=(paddle["rail_top_y"]-frame.top)*SIZE/frame.height if paddle else 682.
                    width=paddle["rail_width_px"]*SIZE/frame.width if paddle else 106.
                    # 独立于靴子追踪状态识别锁车和发射提示。
                    # 换关时即使旧追踪器尚未定位新靴子，仍优先处理发射准备。
                    # 防止上一关的运动状态直接进入新关控制。
                    prompt=menu=None
                    canon=roi._canonical(image,frame)
                    if paddle:
                        prompt=prompt_state(canon)
                        if prompt and (policy.phase!="PREFLIGHT" or not boot or
                                       abs(boot["normalized_center"][0]-paddle["normalized_center_x"])*SIZE>27 or
                                       rail-boot["normalized_center"][1]*SIZE>43):
                            # 确认静止发射提示后，清除上一关的靴子运动关联。
                            # 之后重新定位板车上的靴子。
                            tracker.reset()
                    else:
                        menu=looks_like_menu(canon)
                    focused=controls()
                    if want_exit:break
                    processed=time.monotonic()
                    age=(time.monotonic_ns()-ts)/1e6
                    good_frames=good_frames+1 if age<=args.max_age_ms else 0
                    enabled=bool(armed and focused and good_frames>=2)
                    d=policy.step(ts/1e9,paddle,boot,prompt,menu,rail,width,enabled)
                    if hotkeys.stop_requested.is_set():break
                    space_sent=False
                    if enabled:
                        space_sent=kb.apply(d,processed,layout["regions"]["play"]["screen_center"])
                        if space_sent:
                            policy.acknowledge_space(prompt,processed)
                    else:
                        kb.release()
                    if last_tick:
                        inst=1/max(.001,processed-last_tick)
                        fps=.88*fps+.12*inst if fps else inst
                    last_tick=processed
                    if log:
                        bx,by=(n*SIZE for n in boot["normalized_center"]) if boot else (None,None)
                        log.writerow(dict(t=round(ts/1e9,6),frame_age_ms=round(age,1),state=d.state,
                            prompt=prompt,phase=policy.phase,armed=int(armed),focused=int(focused),input_enabled=int(enabled),paddle_x=paddle["normalized_center_x"]*SIZE if paddle else None,
                            boot_x=bx,boot_y=by,confidence=boot["confidence"] if boot else None,
                            vx=d.vx,vy=d.vy,target=d.target,landing=d.landing,eta=d.eta,key=d.key,
                            space=int(d.space),space_sent=int(space_sent),space_attempts=policy.space_attempts,click=int(d.click),up_go=int(bool(dyn["exit_hint"]))))
                        if processed-last_flush>=1:fp.flush();last_flush=processed
                    if not args.no_preview and processed-last_preview>=1/args.preview_fps:
                        last_preview=processed
                        fmt=lambda x: "-" if x is None else f"{x:.1f}"
                        mode="game" if paddle else "menu" if menu else "paused"
                        lines=[
                            (f"WGC CTRL {fps:.1f} FPS | age {age:.1f} ms | {'ARMED' if armed else 'DISARMED' if args.run else 'DRY RUN'} | {'FOCUS' if kb.focused() else 'BACKGROUND'}",(90,255,90) if enabled else (170,170,240)),
                            (f"{d.state} | key {d.key.upper() or '-'} {'SPACE SENT' if space_sent else 'SPACE PLAN' if d.space else ''} | target {fmt(d.target)} | hit {fmt(d.landing)} | ETA {fmt(d.eta)} s",(100,240,255)),
                            (f"vx {fmt(d.vx)} vy {fmt(d.vy)} | confidence {fmt(boot['confidence'] if boot else None)} | launches {policy.launch_count} | {d.note}",(210,210,210)),
                            ("Global F8 arm/pause | Global F10 exit | Q/Esc close preview",(200,200,200)),
                        ]
                        annotated=overlay(image,frame,d,rail)
                        group={"game":roi.GAME,"menu":roi.MENU,"paused":roi.PAUSED}[mode]
                        preview_layout=dict(layout,regions={k:v for k,v in layout["regions"].items()
                                                           if k in group or k in roi.COMMON})
                        cv2.imshow(title,roi.debug_view(cv2,annotated,preview_layout,mode,lines,crop=not args.full_view,
                            max_width=1000,max_height=760))
                        if cv2.waitKey(1)&0xff in (27,ord("q")):want_exit=True
                        if cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:want_exit=True
            finally:
                kb.release()
    finally:
        if fp:fp.close()
        if not args.no_preview:cv2.destroyAllWindows()


def self_test(args):
    """无需运行游戏的控制逻辑回归测试。"""
    assert reflect(5,0,10)==5 and reflect(13,0,10)==7 and reflect(-3,0,10)==3
    assert reflect(25,0,10)==5 and reflect(-25,0,10)==5
    m=Motion()
    assert m.update([100,100],0.) is None
    assert np.allclose(m.update([110,120],.02),[500,1000])
    assert m.update([120,100],.04)[1]<-500
    p=Policy(args)
    # 测试偏离中心、残留速度及提示或靴子短暂漏检时的发射互锁。
    # LOCK 和 AIM 阶段均不得产生方向键输入。
    cart={"normalized_center_x":.32}
    b={"confidence":.9,"state":"ATTACHED_OR_CONTACT","normalized_center":[.32,.83]}
    f={"confidence":.9,"state":"IN_FLIGHT","normalized_center":[.58,.62]}
    def tick(t,prompt=None,boot=b,enabled=True):
        d=p.step(t,cart,boot,prompt,False,682.,106.,enabled)
        if d.space and enabled:
            p.acknowledge_space(prompt,t)
        return d
    assert not tick(1,"LOCK").space
    d=tick(1.03,"LOCK")
    assert d.space and not d.key and p.sent_prompt=="LOCK"
    for i in range(4):
        d=tick(1.06+i*.03,None,dict(f,normalized_center=[.60+i*.01,.62]))
        assert not d.key and not d.space and d.state=="WAIT AIM"
    d=tick(1.20,"AIM",None)
    assert not d.key and not d.space
    # 测试静止靴子被误判为 IN_FLIGHT 时的处理。
    # 几何位置与独立 AIM 提示共同确认发射条件。
    d=tick(1.23,"AIM",dict(b,state="IN_FLIGHT"))
    assert d.space and not d.key and p.launch_count==1
    for i in range(3):
        d=tick(1.27+i*.03,None,b)
        assert not d.key and not d.space
    assert not tick(1.40,None,f).key
    d=tick(1.43,None,dict(f,normalized_center=[.60,.65]))
    assert d.state=="INTERCEPT" and d.landing is not None and d.key=="d"
    assert p.phase=="FLIGHT"
    assert not tick(1.47,None,None).key

    # 测试新一关出现时首帧无法可靠识别靴子。
    # 旧飞行预测不得转化为新关的瞄准操作。
    p.ball.update([460,410],1.5)
    p.ball.update([480,470],1.53)
    d=tick(1.56,"LOCK",f)
    assert not d.key and not d.space and p.phase=="PREFLIGHT"
    d=tick(1.59,"LOCK",b)
    assert d.space and not d.key and p.sent_prompt=="LOCK"
    assert not tick(1.62,"AIM",b).space
    assert not tick(1.65,"AIM",b).space
    assert not tick(1.7,"AIM",b).space
    d=tick(1.76,"AIM",b)
    assert d.space and not d.key and p.launch_count==2
    # 测试提示持续未变化时的有界重试。
    for t in (1.79,1.82,1.85,2.00,2.30):
        assert not tick(t,"AIM",b).space
    assert tick(2.42,"AIM",b).space
    assert tick(3.08,"AIM",b).space
    assert not tick(4.0,"AIM",b).space and p.space_attempts==3
    # 空跑或后台时不得记录实际按键已发送。
    # 返回 Dota 前台后才能提交成功的发送记录。
    p.reset()
    assert not tick(5.0,"AIM",enabled=False).space
    assert tick(5.03,"AIM",enabled=False).space and p.sent_prompt is None
    assert tick(5.06,"AIM").space and p.sent_prompt=="AIM"
    # 焦点或 ROI 改变时保留已成功发送的空格状态。
    p.reset_observations()
    assert p.sent_prompt=="AIM" and p.phase=="PREFLIGHT"
    # 普通接触没有发射提示，不应发送空格。
    p.reset()
    for i in range(4):
        d=tick(6+i*.04,None)
        assert not d.space and not d.key
    h=GlobalHotkeys()
    h.commands.put("toggle");h.commands.put("stop")
    assert h.drain()==["toggle","stop"] and h.drain()==[]
    print("Self-test passed: off-center start, prompt priority, lock/aim interlock,",
          "level transition, bounded retry, background acknowledgment,",
          "airborne interception, and hotkey queue.")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run",action="store_true",help="allow normal input; global F8 arms/pauses")
    ap.add_argument("--auto-play",action="store_true",help="click verified initial Play menu once per arm session")
    ap.add_argument("--arrows",action="store_true",help="use Left/Right instead of A/D")
    ap.add_argument("--keep-launch-position",action="store_true",
                    help=argparse.SUPPRESS)  # 兼容旧参数；当前始终在原地锁车。
    ap.add_argument("--exe",default="dota2.exe")
    ap.add_argument("--pid",type=int)
    ap.add_argument("--radius",type=float,default=13.,help="estimated boot collision radius (canonical px)")
    ap.add_argument("--latency-ms",type=float,default=45.)
    ap.add_argument("--max-age-ms",type=float,default=110.)
    ap.add_argument("--deadband",type=float,default=6.)
    ap.add_argument("--min-confidence",type=float,default=.64)
    ap.add_argument("--preview-fps",type=float,default=30.)
    ap.add_argument("--full-view",action="store_true")
    ap.add_argument("--no-preview",action="store_true")
    ap.add_argument("--csv",default="boot_agent_output/telemetry.csv",help="CSV output path; empty string disables")
    ap.add_argument("--self-test",action="store_true")
    args=ap.parse_args()
    if not (1<=args.radius<=35 and 1<=args.deadband<=40 and 0<=args.latency_ms<=250
            and 10<=args.max_age_ms<=500 and 0<=args.min_confidence<=1 and 1<=args.preview_fps<=120):
        ap.error("invalid tuning parameter")
    if args.self_test:self_test(args)
    else:run(args)


if __name__=="__main__":
    main()
