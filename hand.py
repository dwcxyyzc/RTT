from libs.PipeLine import PipeLine, ScopedTiming
from libs.AIBase import AIBase
from libs.AI2D import Ai2d
import os
import ujson
from media.media import *
from time import *
import nncase_runtime as nn
import ulab.numpy as np
import time
import image
import aicube
import random
import gc
import sys

# 关键点顺序与绘制逻辑一致：0 腕，1–4 拇指，5 食指根 6PIP 7DIP 8 尖，9–12 中指，13–16 无名指，17–20 小指


def _kp_xy(rs, idx):
    return int(rs[idx * 2]), int(rs[idx * 2 + 1])


def _dist2_sq(ax, ay, bx, by):
    dx = ax - bx
    dy = ay - by
    return dx * dx + dy * dy


def _finger_extended_from_wrist(rs, tip_i, pip_i, ratio_num=112, ratio_den=100):
    """指尖到腕距离大于 PIP 到腕的 ratio 倍则视为伸直（略放宽，利于 1/2/3）。"""
    wx, wy = _kp_xy(rs, 0)
    tx, ty = _kp_xy(rs, tip_i)
    px, py = _kp_xy(rs, pip_i)
    return _dist2_sq(tx, ty, wx, wy) * ratio_den > _dist2_sq(px, py, wx, wy) * ratio_num


def _thumb_palm_reference_scale(rs):
    """掌心尺度：腕—食指根、腕—中指根，用于拇指收掌归一化。"""
    wx, wy = _kp_xy(rs, 0)
    imx, imy = _kp_xy(rs, 5)
    mx, my = _kp_xy(rs, 9)
    d1 = _dist2_sq(wx, wy, imx, imy) ** 0.5
    d2 = _dist2_sq(wx, wy, mx, my) ** 0.5
    s = (d1 + d2) * 0.5
    if s < 24.0:
        s = 24.0
    return s


def _thumb_skeletal_tucked(rs):
    """
    拇指整段骨架是否收在掌内（宽松于「仅看上节 IP 是否折起」）。
    满足任一即视为收起：整段靠近腕—食指根中点；尖靠近 MCP；尖相对腕未明显甩开 IP。
    """
    npts = len(rs) // 2
    if npts < 5:
        return False
    wx, wy = _kp_xy(rs, 0)
    imx, imy = _kp_xy(rs, 5)
    scale = _thumb_palm_reference_scale(rs)
    px = (wx + imx) // 2
    py = (wy + imy) // 2

    max_d = 0.0
    for idx in (1, 2, 3, 4):
        if idx * 2 + 1 >= len(rs):
            break
        jx, jy = _kp_xy(rs, idx)
        d = _dist2_sq(jx, jy, px, py) ** 0.5
        if d > max_d:
            max_d = d
    if max_d <= scale * 0.52:
        return True

    t2x, t2y = _kp_xy(rs, 2)
    t3x, t3y = _kp_xy(rs, 3)
    t4x, t4y = _kp_xy(rs, 4)
    d_tip_mcp = _dist2_sq(t4x, t4y, t2x, t2y) ** 0.5
    if d_tip_mcp <= scale * 0.48:
        return True

    d_tip_w = _dist2_sq(t4x, t4y, wx, wy)
    d_ip_w = _dist2_sq(t3x, t3y, wx, wy)
    if d_ip_w > 0 and d_tip_w * 100 <= d_ip_w * 122:
        return True

    d_mcp_w = _dist2_sq(t2x, t2y, wx, wy)
    if d_mcp_w > 0 and d_tip_w * 100 <= d_mcp_w * 135:
        return True

    return False


def _thumb_extended_loose(rs):
    """拇指参与张开：与「整段收在掌内」互斥，用于 5/6/8/9 等。"""
    return not _thumb_skeletal_tucked(rs)


def _thumb_clearly_extended(rs):
    """拇指明显摆出（手枪等）：先排除收掌，再看尖相对 IP 甩开腕部。"""
    if _thumb_skeletal_tucked(rs):
        return False
    wx, wy = _kp_xy(rs, 0)
    t4x, t4y = _kp_xy(rs, 4)
    t3x, t3y = _kp_xy(rs, 3)
    return _dist2_sq(t4x, t4y, wx, wy) * 100 > _dist2_sq(t3x, t3y, wx, wy) * 118


def _finger_folded_vs_wrist(rs, tip_i, pip_i, tip_vs_pip_pct=108):
    """
    指尖相对腕部未明显超过 PIP→腕距离，视为「收起/未参与伸直」。
    tip_vs_pip_pct 越小越严（用于 8：要求中/无名/小指明显未伸）。
    """
    wx, wy = _kp_xy(rs, 0)
    tx, ty = _kp_xy(rs, tip_i)
    px, py = _kp_xy(rs, pip_i)
    return _dist2_sq(tx, ty, wx, wy) * 100 <= _dist2_sq(px, py, wx, wy) * tip_vs_pip_pct


def _middle_ring_pinky_folded_for_eight(rs):
    """八：中指、无名指、小指均未像计数那样举起。"""
    return (
        _finger_folded_vs_wrist(rs, 12, 10, 108)
        and _finger_folded_vs_wrist(rs, 16, 14, 108)
        and _finger_folded_vs_wrist(rs, 20, 18, 108)
    )


def _middle_clearly_up_for_seven(rs):
    """七：中指明确伸直（高于八的「中指收起」）。"""
    return _finger_extended_from_wrist(rs, 12, 10, 115, 100)


def _thumb_tucked_for_four(rs):
    """四：拇指整段收掌即视为收起，与五指张开区分。"""
    return _thumb_skeletal_tucked(rs)


def _index_mcp_pip_tip_straightness_pct(rs):
    """
    食指第一节（MCP5–PIP6）与第二节是否成一条线：c/(a+b)*100。
    a=MCP–PIP, b=PIP–尖, c=MCP–尖；越接近 100 越直（一为直），明显小于为弯（九）。
    """
    sx, sy = _kp_xy(rs, 5)
    px, py = _kp_xy(rs, 6)
    tx, ty = _kp_xy(rs, 8)
    a = int(_dist2_sq(sx, sy, px, py) ** 0.5)
    b = int(_dist2_sq(px, py, tx, ty) ** 0.5)
    c = int(_dist2_sq(sx, sy, tx, ty) ** 0.5)
    den = a + b
    if den < 2:
        return 0
    return c * 100 // den


def _index_first_phalanx_straight(rs):
    """食指第一指节（掌骨关节到 PIP）伸直：MCP–PIP–尖近乎共线。"""
    pct = _index_mcp_pip_tip_straightness_pct(rs)
    return pct >= 84


def _index_skeleton_acute_angle(rs):
    """
    食指粉色折线 5–6–7–8 在 PIP(6) 或 DIP(7) 处出现锐角（内角 < 90°）。
    三角形余弦：∠(5-6-7) 对边 d57，cos∠6 = (d56²+d67²−d57²)/(2·d56·d67)；
    共线伸直时 cos≈−1；弯折成锐角时 cos>0（分子 n6 为正且足够大）。
    """
    if len(rs) // 2 < 9:
        return False
    sx, sy = _kp_xy(rs, 5)
    px, py = _kp_xy(rs, 6)
    dx, dy = _kp_xy(rs, 7)
    tx, ty = _kp_xy(rs, 8)
    d56 = int(_dist2_sq(sx, sy, px, py) ** 0.5)
    d67 = int(_dist2_sq(px, py, dx, dy) ** 0.5)
    d78 = int(_dist2_sq(dx, dy, tx, ty) ** 0.5)
    if d56 < 3 or d67 < 3 or d78 < 2:
        return False
    d57 = int(_dist2_sq(sx, sy, dx, dy) ** 0.5)
    n6 = d56 * d56 + d67 * d67 - d57 * d57
    den6 = 2 * d56 * d67
    if den6 > 0 and n6 * 100 > den6 * 10:
        return True
    d68 = int(_dist2_sq(px, py, tx, ty) ** 0.5)
    n7 = d67 * d67 + d78 * d78 - d68 * d68
    den7 = 2 * d67 * d78
    if den7 > 0 and n7 * 100 > den7 * 10:
        return True
    return False


def _thumb_chain_bent_for_gesture(rs, straight_pct=94):
    """
    拇指骨架 2(MCP)–3(IP)–4(尖) 链上存在明显折角（非整条共线）。
    与 `_thumb_skeletal_tucked` 不同：允许拇尖外翘，但整体像「弯拇指」而非甩直。
    straight_pct：c*100/(a+b) 大于等于此值视为「甩直」，返回 False。
    """
    if len(rs) // 2 < 5:
        return False
    t2x, t2y = _kp_xy(rs, 2)
    t3x, t3y = _kp_xy(rs, 3)
    t4x, t4y = _kp_xy(rs, 4)
    a = int(_dist2_sq(t2x, t2y, t3x, t3y) ** 0.5)
    b = int(_dist2_sq(t3x, t3y, t4x, t4y) ** 0.5)
    c = int(_dist2_sq(t2x, t2y, t4x, t4y) ** 0.5)
    den = a + b
    if den < 2:
        return False
    return c * 100 < den * straight_pct


def _four_fingers_strong_for_five(rs):
    """五指张开：四指「伸直」判定略严，减少与四指张开的混淆。"""
    return (
        _finger_extended_from_wrist(rs, 8, 6, 117, 100)
        and _finger_extended_from_wrist(rs, 12, 10, 117, 100)
        and _finger_extended_from_wrist(rs, 16, 14, 117, 100)
        and _finger_extended_from_wrist(rs, 20, 18, 117, 100)
    )


def recognize_digit_gesture(rs):
    """
    根据单手关键点识别数字手势 1–9，无法区分时返回 0。
    2=仅食指+中指伸直；8=拇指+食指伸直且其余三指收起；7=拇+食+中指伸直（无名小指收起）。
    一：与「九」同前置（仅食指、拇收、余指收），食指骨架近直线 + 第一节伸直判 1。
    九：同上前置 + 食指折线 5–6–7–8 在 PIP 或 DIP 处出现锐角（见 `_index_skeleton_acute_angle`）。
    """
    npts = len(rs) // 2
    if npts < 21:
        return 0

    t = _thumb_extended_loose(rs)
    i = _finger_extended_from_wrist(rs, 8, 6)
    m = _finger_extended_from_wrist(rs, 12, 10)
    r = _finger_extended_from_wrist(rs, 16, 14)
    p = _finger_extended_from_wrist(rs, 20, 18)

    if t and p and (not i) and (not m) and (not r):
        return 6

    # 九：在「一」的检测基础上，食指粉骨架（5–6–7–8）出现锐角即判 9（先于 1）
    if i and (not m) and (not r) and (not p) and (not t) and _index_skeleton_acute_angle(rs):
        return 9

    # 一：同前置 + 食指第一节伸直且无锐角（锐角已由上分支判为 9）
    if i and (not m) and (not r) and (not p) and (not t) and _index_first_phalanx_straight(rs):
        return 1

    # 八：拇+食，中/无名/小指明显未伸（与七硬分界：七的中指必须起来）
    if t and i and _middle_ring_pinky_folded_for_eight(rs):
        return 8

    # 七：拇+食+中指明确伸直，无名小指收起，且拇指达到「手枪」张开度
    if (
        _thumb_clearly_extended(rs)
        and i
        and _middle_clearly_up_for_seven(rs)
        and (not r)
        and (not p)
    ):
        return 7

    # 二：剪刀手——食+中伸直，无名小指收起，且拇指未达到手枪张开（避免判成 7）
    if i and m and (not r) and (not p) and (not _thumb_clearly_extended(rs)):
        return 2

    # 五：四指强伸直 + 拇指张开；四略严减少与「四」互跳
    if (
        t
        and i
        and m
        and r
        and p
        and _four_fingers_strong_for_five(rs)
        and _index_first_phalanx_straight(rs)
    ):
        return 5

    # 四：四指伸直 + 拇指未张开（宽松）且收起启发式为真
    if i and m and r and p and (not t) and _thumb_tucked_for_four(rs):
        return 4

    if i and m and r and (not p):
        return 3

    cnt = int(t) + int(i) + int(m) + int(r) + int(p)
    if cnt == 4 and (not t) and i and m and r and p:
        return 4
    if cnt == 4 and (not t) and i and m and r and (not p):
        return 3
    if cnt == 4 and (not t) and i and m and (not r) and (not p):
        return 2
    if cnt == 4 and (not t) and i and (not m) and (not r) and (not p) and _index_first_phalanx_straight(rs):
        return 1

    return 0


# 自定义手掌检测任务类
class HandDetApp(AIBase):
    def __init__(self,kmodel_path,labels,model_input_size,anchors,confidence_threshold=0.2,nms_threshold=0.5,nms_option=False, strides=[8,16,32],rgb888p_size=[1920,1080],display_size=[1920,1080],debug_mode=0):
        super().__init__(kmodel_path,model_input_size,rgb888p_size,debug_mode)
        # kmodel路径
        self.kmodel_path=kmodel_path
        self.labels=labels
        # 检测模型输入分辨率
        self.model_input_size=model_input_size
        # 置信度阈值
        self.confidence_threshold=confidence_threshold
        # nms阈值
        self.nms_threshold=nms_threshold
        # 锚框,目标检测任务使用
        self.anchors=anchors
        # 特征下采样倍数
        self.strides = strides
        # NMS选项，如果为True做类间NMS,如果为False做类内NMS
        self.nms_option = nms_option
        # sensor给到AI的图像分辨率，宽16字节对齐
        self.rgb888p_size=[ALIGN_UP(rgb888p_size[0],16),rgb888p_size[1]]
        # 视频输出VO分辨率，宽16字节对齐
        self.display_size=[ALIGN_UP(display_size[0],16),display_size[1]]
        # debug模式
        self.debug_mode=debug_mode
        # Ai2d实例用于实现预处理
        self.ai2d=Ai2d(debug_mode)
        # 设置ai2d的输入输出的格式和数据类型
        self.ai2d.set_ai2d_dtype(nn.ai2d_format.NCHW_FMT,nn.ai2d_format.NCHW_FMT,np.uint8, np.uint8)

    # 配置预处理操作，这里使用了pad和resize，Ai2d支持crop/shift/pad/resize/affine，具体代码请打开/sdcard/app/libs/AI2D.py查看
    def config_preprocess(self,input_image_size=None):
        with ScopedTiming("set preprocess config",self.debug_mode > 0):
            # 初始化ai2d预处理配置，默认为sensor给到AI的尺寸，可以通过设置input_image_size自行修改输入尺寸
            ai2d_input_size = input_image_size if input_image_size else self.rgb888p_size
            # 计算padding参数并应用pad操作，以确保输入图像尺寸与模型输入尺寸匹配
            top, bottom, left, right = self.get_padding_param()
            self.ai2d.pad([0, 0, 0, 0, top, bottom, left, right], 0, [114, 114, 114])
            # 使用双线性插值进行resize操作，调整图像尺寸以符合模型输入要求
            self.ai2d.resize(nn.interp_method.tf_bilinear, nn.interp_mode.half_pixel)
            # 构建预处理流程,参数为预处理输入tensor的shape和预处理输出的tensor的shape
            self.ai2d.build([1,3,ai2d_input_size[1],ai2d_input_size[0]],[1,3,self.model_input_size[1],self.model_input_size[0]])

    # 自定义当前任务的后处理，用于处理模型输出结果，这里使用了aicube库的anchorbasedet_post_process接口
    def postprocess(self,results):
        with ScopedTiming("postprocess",self.debug_mode > 0):
            dets = aicube.anchorbasedet_post_process(results[0], results[1], results[2], self.model_input_size, self.rgb888p_size, self.strides, len(self.labels), self.confidence_threshold, self.nms_threshold, self.anchors, self.nms_option)
            # 返回手掌检测结果
            return dets

    # 计算padding参数，确保输入图像尺寸与模型输入尺寸匹配
    def get_padding_param(self):
        # 根据目标宽度和高度计算比例因子
        dst_w = self.model_input_size[0]
        dst_h = self.model_input_size[1]
        input_width = self.rgb888p_size[0]
        input_high = self.rgb888p_size[1]
        ratio_w = dst_w / input_width
        ratio_h = dst_h / input_high
        # 选择较小的比例因子，以确保图像内容完整
        if ratio_w < ratio_h:
            ratio = ratio_w
        else:
            ratio = ratio_h
        # 计算新的宽度和高度
        new_w = int(ratio * input_width)
        new_h = int(ratio * input_high)
        # 计算宽度和高度的差值，并确定padding的位置
        dw = (dst_w - new_w) / 2
        dh = (dst_h - new_h) / 2
        top = int(round(dh - 0.1))
        bottom = int(round(dh + 0.1))
        left = int(round(dw - 0.1))
        right = int(round(dw + 0.1))
        return top, bottom, left, right

# 自定义手势关键点检测任务类
class HandKPDetApp(AIBase):
    def __init__(self,kmodel_path,model_input_size,rgb888p_size=[1920,1080],display_size=[1920,1080],debug_mode=0):
        super().__init__(kmodel_path,model_input_size,rgb888p_size,debug_mode)
        # kmodel路径
        self.kmodel_path=kmodel_path
        # 检测模型输入分辨率
        self.model_input_size=model_input_size
        # sensor给到AI的图像分辨率，宽16字节对齐
        self.rgb888p_size=[ALIGN_UP(rgb888p_size[0],16),rgb888p_size[1]]
        # 视频输出VO分辨率，宽16字节对齐
        self.display_size=[ALIGN_UP(display_size[0],16),display_size[1]]
        self.crop_params=[]
        # debug模式
        self.debug_mode=debug_mode
        # Ai2d实例用于实现预处理
        self.ai2d=Ai2d(debug_mode)
        # 设置ai2d的输入输出的格式和数据类型
        self.ai2d.set_ai2d_dtype(nn.ai2d_format.NCHW_FMT,nn.ai2d_format.NCHW_FMT,np.uint8, np.uint8)

    # 配置预处理操作，这里使用了crop和resize，Ai2d支持crop/shift/pad/resize/affine，具体代码请打开/sdcard/app/libs/AI2D.py查看
    def config_preprocess(self,det,input_image_size=None):
        with ScopedTiming("set preprocess config",self.debug_mode > 0):
            ai2d_input_size=input_image_size if input_image_size else self.rgb888p_size
            self.crop_params = self.get_crop_param(det)
            self.ai2d.crop(self.crop_params[0],self.crop_params[1],self.crop_params[2],self.crop_params[3])
            self.ai2d.resize(nn.interp_method.tf_bilinear, nn.interp_mode.half_pixel)
            self.ai2d.build([1,3,ai2d_input_size[1],ai2d_input_size[0]],[1,3,self.model_input_size[1],self.model_input_size[0]])

    # 自定义后处理，results是模型输出的array列表
    def postprocess(self,results):
        with ScopedTiming("postprocess",self.debug_mode > 0):
            results=results[0].reshape(results[0].shape[0]*results[0].shape[1])
            results_show = np.zeros(results.shape,dtype=np.int16)
            results_show[0::2] = results[0::2] * self.crop_params[3] + self.crop_params[0]
            results_show[1::2] = results[1::2] * self.crop_params[2] + self.crop_params[1]
            results_show[0::2] = results_show[0::2] * (self.display_size[0] / self.rgb888p_size[0])
            results_show[1::2] = results_show[1::2] * (self.display_size[1] / self.rgb888p_size[1])
            return results_show

    # 计算crop参数
    def get_crop_param(self,det_box):
        x1, y1, x2, y2 = det_box[2],det_box[3],det_box[4],det_box[5]
        w,h= int(x2 - x1),int(y2 - y1)
        w_det = int(float(x2 - x1) * self.display_size[0] // self.rgb888p_size[0])
        h_det = int(float(y2 - y1) * self.display_size[1] // self.rgb888p_size[1])
        x_det = int(x1*self.display_size[0] // self.rgb888p_size[0])
        y_det = int(y1*self.display_size[1] // self.rgb888p_size[1])
        length = max(w, h)/2
        cx = (x1+x2)/2
        cy = (y1+y2)/2
        ratio_num = 1.26*length
        x1_kp = int(max(0,cx-ratio_num))
        y1_kp = int(max(0,cy-ratio_num))
        x2_kp = int(min(self.rgb888p_size[0]-1, cx+ratio_num))
        y2_kp = int(min(self.rgb888p_size[1]-1, cy+ratio_num))
        w_kp = int(x2_kp - x1_kp + 1)
        h_kp = int(y2_kp - y1_kp + 1)
        return [x1_kp, y1_kp, w_kp, h_kp]


# 九宫格 1–6 格文案（7–9 格不显示文字）
_NINE_GRID_LABELS = ("厨房灯", "卧室灯", "浴室灯", "客厅灯", "窗帘开关", "空调开关")


# 手掌关键点检测任务
class HandKeyPointDet:
    def __init__(self,hand_det_kmodel,hand_kp_kmodel,det_input_size,kp_input_size,labels,anchors,confidence_threshold=0.25,nms_threshold=0.3,nms_option=False,strides=[8,16,32],rgb888p_size=[1280,720],display_size=[1920,1080],debug_mode=0):
        # 手掌检测模型路径
        self.hand_det_kmodel=hand_det_kmodel
        # 手掌关键点模型路径
        self.hand_kp_kmodel=hand_kp_kmodel
        # 手掌检测模型输入分辨率
        self.det_input_size=det_input_size
        # 手掌关键点模型输入分辨率
        self.kp_input_size=kp_input_size
        self.labels=labels
        # anchors
        self.anchors=anchors
        # 置信度阈值
        self.confidence_threshold=confidence_threshold
        # nms阈值
        self.nms_threshold=nms_threshold
        # nms选项
        self.nms_option=nms_option
        # 特征图对于输入的下采样倍数
        self.strides=strides
        # sensor给到AI的图像分辨率，宽16字节对齐
        self.rgb888p_size=[ALIGN_UP(rgb888p_size[0],16),rgb888p_size[1]]
        # 视频输出VO分辨率，宽16字节对齐
        self.display_size=[ALIGN_UP(display_size[0],16),display_size[1]]
        # debug_mode模式
        self.debug_mode=debug_mode
        self.hand_det=HandDetApp(self.hand_det_kmodel,self.labels,model_input_size=self.det_input_size,anchors=self.anchors,confidence_threshold=self.confidence_threshold,nms_threshold=self.nms_threshold,nms_option=self.nms_option,strides=self.strides,rgb888p_size=self.rgb888p_size,display_size=self.display_size,debug_mode=0)
        self.hand_kp=HandKPDetApp(self.hand_kp_kmodel,model_input_size=self.kp_input_size,rgb888p_size=self.rgb888p_size,display_size=self.display_size)
        self.hand_det.config_preprocess()
        self._uart = None
        self._uart_stable_gesture = 0
        self._uart_stable_count = 0
        self._uart_sent_marker = -1

    def _uart_ensure(self):
        """初始化 UART2（引脚 11/12），失败则本帧跳过发送。"""
        if self._uart is not None:
            return self._uart is not False
        try:
            from machine import FPIOA
            from machine import UART as MP_UART

            fpioa = FPIOA()
            fpioa.set_function(11, FPIOA.UART2_TXD)
            fpioa.set_function(12, FPIOA.UART2_RXD)
            self._uart = MP_UART(
                MP_UART.UART2,
                baudrate=115200,
                bits=MP_UART.EIGHTBITS,
                parity=MP_UART.PARITY_NONE,
                stop=MP_UART.STOPBITS_ONE,
            )
            return True
        except Exception:
            self._uart = False
            return False

    def _uart_send_digit(self, digit):
        msg = "%d\n" % int(digit)
        try:
            print("[UART TX] " + repr(msg))
        except Exception:
            pass
        if not self._uart_ensure() or self._uart is False:
            return
        try:
            self._uart.write(msg)
        except Exception as e:
            try:
                print("[UART TX] write失败:", e)
            except Exception:
                pass

    def _maybe_send_uart_stable(self, gesture):
        """
        同一手势连续超过 5 帧（即第 6 帧起）向串口发送一次对应数字；
        手势回到 0 或未识别后，再次稳定可再次发送。
        """
        if gesture == 0:
            self._uart_stable_gesture = 0
            self._uart_stable_count = 0
            self._uart_sent_marker = -1
            return
        if gesture == self._uart_stable_gesture:
            self._uart_stable_count += 1
        else:
            self._uart_stable_gesture = gesture
            self._uart_stable_count = 1
            self._uart_sent_marker = -1
        if self._uart_stable_count > 10 and self._uart_sent_marker != gesture:
            self._uart_send_digit(gesture)
            self._uart_sent_marker = gesture

    @staticmethod
    def _primary_hand_index(dets):
        """面积最大的手用于数字识别，避免多只手时结果乱跳。"""
        if not dets:
            return -1
        best_i = 0
        best_a = -1
        for k, det in enumerate(dets):
            x1, y1, x2, y2 = det[2], det[3], det[4], det[5]
            a = int(x2 - x1) * int(y2 - y1)
            if a > best_a:
                best_a = a
                best_i = k
        return best_i

    def _draw_gesture_hud(self, pl, gesture):
        """在画面左上角绘制半透明信息框与识别结果。"""
        dw, dh = self.display_size[0], self.display_size[1]
        bx, by, bw, bh = 10, 10, min(340, dw - 20), 58
        pl.osd_img.draw_rectangle(bx, by, bw, bh, color=(255, 40, 40, 50), thickness=2, fill=True)
        pl.osd_img.draw_rectangle(bx, by, bw, bh, color=(255, 0, 200, 255), thickness=2, fill=False)
        if gesture > 0:
            text = "手势数字: %d" % gesture
            tc = (255, 0, 255, 0)
        else:
            text = "手势: 未识别 (1-9)"
            tc = (255, 200, 200, 200)
        try:
            pl.osd_img.draw_string_advanced(bx + 12, by + 14, 26, text, color=tc)
        except Exception:
            try:
                pl.osd_img.draw_string(bx + 12, by + 18, text, color=tc, scale=2)
            except Exception:
                pass

    def _draw_nine_grid(self, pl, gesture):
        """
        右上角 3×3：1–6 为厨房灯…空调开关文案；7–9 无字。
        当前识别手势对应格绿色粗框选中。
        """
        dw, dh = self.display_size[0], self.display_size[1]
        margin = 8
        gap = max(4, min(10, dw // 100))
        cell = max(72, min(110, (dw - 2 * margin - 200) // 3))
        grid_w = 3 * cell + 2 * gap
        grid_h = 3 * cell + 2 * gap
        x0 = dw - margin - grid_w
        y0 = margin
        if x0 < margin:
            x0 = margin
        sel_green = (255, 0, 220, 0)
        idle_line = (255, 90, 90, 90)
        fill_idle = (255, 25, 25, 30)
        fs = max(12, min(18, cell // 5))

        for r in range(3):
            for c in range(3):
                d = r * 3 + c + 1
                cx = x0 + c * (cell + gap)
                cy = y0 + r * (cell + gap)
                pl.osd_img.draw_rectangle(
                    cx, cy, cell, cell, color=fill_idle, thickness=1, fill=True
                )
                is_sel = gesture == d
                bc = sel_green if is_sel else idle_line
                th = 4 if is_sel else 1
                pl.osd_img.draw_rectangle(cx, cy, cell, cell, color=bc, thickness=th, fill=False)
                if d <= 6:
                    label = _NINE_GRID_LABELS[d - 1]
                    tx = cx + 4
                    ty = cy + 6
                    try:
                        if d == 5 and len(label) > 3:
                            pl.osd_img.draw_string_advanced(
                                tx, ty, fs, label[:2], color=(255, 210, 210, 210)
                            )
                            pl.osd_img.draw_string_advanced(
                                tx, ty + fs + 2, fs, label[2:], color=(255, 210, 210, 210)
                            )
                        else:
                            pl.osd_img.draw_string_advanced(
                                tx, ty, fs, label, color=(255, 210, 210, 210)
                            )
                    except Exception:
                        try:
                            pl.osd_img.draw_string(
                                tx, ty, label, color=(255, 220, 220, 220), scale=1
                            )
                        except Exception:
                            pass

    # run函数
    def run(self,input_np):
        # 手掌检测
        det_boxes=self.hand_det.run(input_np)
        hand_res=[]
        boxes=[]
        for det_box in det_boxes:
            # 对检测到的每个手掌执行手势关键点识别
            x1, y1, x2, y2 = det_box[2],det_box[3],det_box[4],det_box[5]
            w,h= int(x2 - x1),int(y2 - y1)
            # 丢弃不合理的框
            if (h<(0.1*self.rgb888p_size[1])):
                continue
            if (w<(0.25*self.rgb888p_size[0]) and ((x1<(0.03*self.rgb888p_size[0])) or (x2>(0.97*self.rgb888p_size[0])))):
                continue
            if (w<(0.15*self.rgb888p_size[0]) and ((x1<(0.01*self.rgb888p_size[0])) or (x2>(0.99*self.rgb888p_size[0])))):
                continue
            self.hand_kp.config_preprocess(det_box)
            results_show=self.hand_kp.run(input_np)
            boxes.append(det_box)
            hand_res.append(results_show)
        return boxes,hand_res

    # 绘制效果，绘制手掌关键点、检测框
    def draw_result(self,pl,dets,hand_res):
        pl.osd_img.clear()
        gesture = 0
        pi = self._primary_hand_index(dets)
        if pi >= 0 and pi < len(hand_res):
            gesture = recognize_digit_gesture(hand_res[pi])
        self._maybe_send_uart_stable(gesture)
        self._draw_gesture_hud(pl, gesture)
        self._draw_nine_grid(pl, gesture)
        if dets:
            for k in range(len(dets)):
                det_box=dets[k]
                x1, y1, x2, y2 = det_box[2],det_box[3],det_box[4],det_box[5]
                w,h= int(x2 - x1),int(y2 - y1)
                w_det = int(float(x2 - x1) * self.display_size[0] // self.rgb888p_size[0])
                h_det = int(float(y2 - y1) * self.display_size[1] // self.rgb888p_size[1])
                x_det = int(x1*self.display_size[0] // self.rgb888p_size[0])
                y_det = int(y1*self.display_size[1] // self.rgb888p_size[1])
                pl.osd_img.draw_rectangle(x_det, y_det, w_det, h_det, color=(255, 0, 255, 0), thickness = 2)

                results_show=hand_res[k]
                for i in range(len(results_show) // 2):
                    pl.osd_img.draw_circle(results_show[i*2], results_show[i*2+1], 1, color=(255, 0, 255, 0),fill=False)
                for i in range(5):
                    j = i*8
                    if i==0:
                        R = 255; G = 0; B = 0
                    if i==1:
                        R = 255; G = 0; B = 255
                    if i==2:
                        R = 255; G = 255; B = 0
                    if i==3:
                        R = 0; G = 255; B = 0
                    if i==4:
                        R = 0; G = 0; B = 255
                    pl.osd_img.draw_line(results_show[0], results_show[1], results_show[j+2], results_show[j+3], color=(255,R,G,B), thickness = 3)
                    pl.osd_img.draw_line(results_show[j+2], results_show[j+3], results_show[j+4], results_show[j+5], color=(255,R,G,B), thickness = 3)
                    pl.osd_img.draw_line(results_show[j+4], results_show[j+5], results_show[j+6], results_show[j+7], color=(255,R,G,B), thickness = 3)
                    pl.osd_img.draw_line(results_show[j+6], results_show[j+7], results_show[j+8], results_show[j+9], color=(255,R,G,B), thickness = 3)



if __name__=="__main__":
    # 显示模式，默认"hdmi",可以选择"hdmi"和"lcd"
    display_mode="lcd"
    # k230保持不变，k230d可调整为[640,360]
    rgb888p_size = [1920, 1080]

    if display_mode=="hdmi":
        display_size=[1920,1080]
    else:
        display_size=[800,480]
    # 手掌检测模型路径
    hand_det_kmodel_path="/sdcard/examples/kmodel/hand_det.kmodel"
    # 手部关键点模型路径
    hand_kp_kmodel_path="/sdcard/examples/kmodel/handkp_det.kmodel"
    # 其它参数
    anchors_path="/sdcard/examples/utils/prior_data_320.bin"
    hand_det_input_size=[512,512]
    hand_kp_input_size=[256,256]
    confidence_threshold=0.2
    nms_threshold=0.5
    labels=["hand"]
    anchors = [26,27, 53,52, 75,71, 80,99, 106,82, 99,134, 140,113, 161,172, 245,276]

    # 初始化PipeLine，只关注传给AI的图像分辨率，显示的分辨率
    pl=PipeLine(rgb888p_size=rgb888p_size,display_size=display_size,display_mode=display_mode)
    pl.create()
    hkd=HandKeyPointDet(hand_det_kmodel_path,hand_kp_kmodel_path,det_input_size=hand_det_input_size,kp_input_size=hand_kp_input_size,labels=labels,anchors=anchors,confidence_threshold=confidence_threshold,nms_threshold=nms_threshold,nms_option=False,strides=[8,16,32],rgb888p_size=rgb888p_size,display_size=display_size)
    try:
        while True:
            os.exitpoint()
            with ScopedTiming("total",1):
                img=pl.get_frame()                      # 获取当前帧
                det_boxes,hand_res=hkd.run(img)         # 推理当前帧
                hkd.draw_result(pl,det_boxes,hand_res)  # 绘制推理结果
                pl.show_image()                         # 展示推理结果
                try:
                    gc.collect()
                except Exception:
                    pass
                try:
                    nn.shrink_memory_pool()
                except Exception:
                    pass
    except Exception as e:
        sys.print_exception(e)
    finally:
        try:
            hkd.hand_det.deinit()
        except Exception:
            pass
        try:
            hkd.hand_kp.deinit()
        except Exception:
            pass
        try:
            pl.destroy()
        except Exception:
            pass
        try:
            os.exitpoint(os.EXITPOINT_ENABLE_SLEEP)
        except Exception:
            pass
        try:
            time.sleep_ms(100)
        except Exception:
            time.sleep(0.1)
        try:
            nn.shrink_memory_pool()
        except Exception:
            pass
        try:
            gc.collect()
        except Exception:
            pass
