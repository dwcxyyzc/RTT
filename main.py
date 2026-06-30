from libs.PipeLine import PipeLine, ScopedTiming
from libs.AIBase import AIBase
from libs.AI2D import Ai2d
import os
from media.media import *
from time import *
import nncase_runtime as nn
import ulab.numpy as np
import time
import image
import aidemo
import gc
import sys
import math
from machine import UART
from machine import FPIOA

# 串口上报：UART2，115200（与官方示例一致：11=TX，12=RX）
_UART2_TX_PIN = 11
_UART2_RX_PIN = 12
# 串口仅发 ASCII 一行一条（边沿触发）；不含中文，上位机按关键字区分功能
UART_MSG_GAZE_OFFSET = "GAZE_OFFSET\n"  # 视线偏移/注视异常
UART_MSG_YAWN_ALERT = "YAWN_ALERT\n"  # 哈欠相关疲劳


def init_uart2():
    """按 K230 官方示例顺序：FPIOA 映射 → UART2 初始化。"""
    fpioa = FPIOA()
    fpioa.set_function(_UART2_TX_PIN, FPIOA.UART2_TXD)
    fpioa.set_function(_UART2_RX_PIN, FPIOA.UART2_RXD)
    uart = UART(
        UART.UART2,
        baudrate=115200,
        bits=UART.EIGHTBITS,
        parity=UART.PARITY_NONE,
        stop=UART.STOPBITS_ONE,
    )
    return uart


def uart2_send_line(uart, message):
    """发送一行 ASCII 文本（与官方示例一致用 str）；报文常量以 LF 结尾。"""
    if not isinstance(message, str):
        message = str(message)
    print("[UART2 TX]", message.rstrip("\r\n"))
    uart.write(message)
    time.sleep_ms(2)


# =============================================================================
# 疲劳判断参数说明（可按实车/摄像头标定后修改）
# -----------------------------------------------------------------------------
# 【注视方向】来自 eye_gaze 模型输出的 pitch/yaw（弧度）。数值越大表示偏离“正视”越多。
#   视线偏移由 gaze_offset_config（GazeOffsetConfig）与 set_gaze_offset_config 配置。
#   当 |pitch| 或 |yaw| 任一侧超过对应阈值则记为当帧“视线异常”；连续 hold_frames 帧则触发注视异常。
#
# 【打哈欠】仅用内唇 MAR；须同时满足：① 高于阈值 ② 相对慢基线突增 ③ 相对近 YAWN_RING_LEN 帧内最低值的开幅
#   （闭嘴时 MAR 往往稳定在某区间，开幅≈0；真哈欠会先低后高，开幅大。）
#   YAWN_RING_LEN / YAWN_MAR_OPENING_RANGE : 滑动窗口长度与最小开幅，抑制「闭嘴仍高」的静态误报。
#   YAWN_MAR_EMA_* : 慢基线，与突增配合。
#   YAWN_MIN_FRAMES / COOLDOWN : 连续大嘴帧、两次哈欠计数最小间隔（帧）。
#   YAWN_WINDOW_MS / YAWN_COUNT_FOR_FATIGUE : 最近 YAWN_WINDOW_MS 毫秒内累计哈欠次数达到该值 → 哈欠疲劳（与帧率无关）。
#
# 【综合判定】
#   任一条件成立 → 输出疲劳：注视异常持续；或 1 分钟内检测到足够次数哈欠。
# =============================================================================


class GazeOffsetConfig:
    """视线偏移判定的可配置参数（度与帧数）。调大 pitch/yaw 阈值 → 更不灵敏；调大 hold_frames → 需更久才报警。"""

    def __init__(self, pitch_deg_limit=32.0, yaw_deg_limit=40.0, hold_frames=5):
        self.pitch_deg_limit = float(pitch_deg_limit)
        self.yaw_deg_limit = float(yaw_deg_limit)
        self.hold_frames = int(hold_frames)


# 进程内默认可调实例；在 __main__ 中可调用 set_gaze_offset_config(...) 覆盖
gaze_offset_config = GazeOffsetConfig(
    pitch_deg_limit=32.0,
    yaw_deg_limit=40.0,
    hold_frames=5,
)


def set_gaze_offset_config(
    pitch_deg_limit=None,
    yaw_deg_limit=None,
    hold_frames=None,
    config=None,
):
    """
    调整视线偏移灵敏度（不新建 FatigueState 时下一帧起生效；已有状态会沿用同一份 gaze_offset_config 引用，因此改字段即可）。

    方式一：关键字覆盖若干项
        set_gaze_offset_config(pitch_deg_limit=38, yaw_deg_limit=45)
    方式二：整体替换
        set_gaze_offset_config(config=GazeOffsetConfig(35, 42, 6))
    """
    global gaze_offset_config
    if config is not None:
        if not isinstance(config, GazeOffsetConfig):
            raise TypeError("config 须为 GazeOffsetConfig 实例")
        gaze_offset_config = config
        return
    c = gaze_offset_config
    if pitch_deg_limit is not None:
        c.pitch_deg_limit = float(pitch_deg_limit)
    if yaw_deg_limit is not None:
        c.yaw_deg_limit = float(yaw_deg_limit)
    if hold_frames is not None:
        c.hold_frames = int(hold_frames)


YAWN_MAR_THRESHOLD = 0.38
YAWN_MAR_SUSTAIN_DELTA = 0.042
YAWN_MAR_EMA_ALPHA = 0.06
YAWN_MAR_EMA_INIT = 0.24
YAWN_RING_LEN = 15
YAWN_MAR_OPENING_RANGE = 0.09
YAWN_MIN_FRAMES = 1
YAWN_COOLDOWN_FRAMES = 6
YAWN_WINDOW_MS = 60 * 1000
YAWN_COUNT_FOR_FATIGUE = 1


def _mouth_inner_mar_106(pred_flat):
    """仅内唇竖直跨度/嘴宽；外唇不参与，避免闭嘴时外轮廓抖动被当成张嘴。"""
    def pt(idx):
        return pred_flat[idx * 2], pred_flat[idx * 2 + 1]

    lip_out = [52, 55, 56, 53, 59, 58, 61, 68, 67, 71, 63, 64]
    lip_in = [65, 54, 60, 57, 69, 70, 62, 66]
    xs = [pt(i)[0] for i in lip_out]
    ys_in = [pt(i)[1] for i in lip_in]
    mouth_w = max(xs) - min(xs)
    if mouth_w < 1e-3:
        mouth_w = 1e-3
    return (max(ys_in) - min(ys_in)) / mouth_w


class FaceDetApp(AIBase):
    def __init__(self, kmodel_path, model_input_size, anchors, confidence_threshold=0.25, nms_threshold=0.3,
                 rgb888p_size=[1280, 720], display_size=[1920, 1080], debug_mode=0):
        super().__init__(kmodel_path, model_input_size, rgb888p_size, debug_mode)
        self.kmodel_path = kmodel_path
        self.model_input_size = model_input_size
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.anchors = anchors
        self.rgb888p_size = [ALIGN_UP(rgb888p_size[0], 16), rgb888p_size[1]]
        self.display_size = [ALIGN_UP(display_size[0], 16), display_size[1]]
        self.debug_mode = debug_mode
        self.ai2d = Ai2d(debug_mode)
        self.ai2d.set_ai2d_dtype(nn.ai2d_format.NCHW_FMT, nn.ai2d_format.NCHW_FMT, np.uint8, np.uint8)

    def config_preprocess(self, input_image_size=None):
        with ScopedTiming("set preprocess config", self.debug_mode > 0):
            ai2d_input_size = input_image_size if input_image_size else self.rgb888p_size
            self.ai2d.pad(self.get_pad_param(), 0, [104, 117, 123])
            self.ai2d.resize(nn.interp_method.tf_bilinear, nn.interp_mode.half_pixel)
            self.ai2d.build([1, 3, ai2d_input_size[1], ai2d_input_size[0]],
                            [1, 3, self.model_input_size[1], self.model_input_size[0]])

    def postprocess(self, results):
        with ScopedTiming("postprocess", self.debug_mode > 0):
            res = aidemo.face_det_post_process(self.confidence_threshold, self.nms_threshold,
                                                 self.model_input_size[0], self.anchors, self.rgb888p_size, results)
            if len(res) == 0:
                return res
            return res[0]

    def get_pad_param(self):
        dst_w = self.model_input_size[0]
        dst_h = self.model_input_size[1]
        ratio_w = dst_w / self.rgb888p_size[0]
        ratio_h = dst_h / self.rgb888p_size[1]
        ratio = ratio_w if ratio_w < ratio_h else ratio_h
        new_w = (int)(ratio * self.rgb888p_size[0])
        new_h = (int)(ratio * self.rgb888p_size[1])
        dw = (dst_w - new_w) / 2
        dh = (dst_h - new_h) / 2
        top = (int)(round(0))
        bottom = (int)(round(dh * 2 + 0.1))
        left = (int)(round(0))
        right = (int)(round(dw * 2 - 0.1))
        return [0, 0, 0, 0, top, bottom, left, right]


class EyeGazeApp(AIBase):
    def __init__(self, kmodel_path, model_input_size, rgb888p_size=[1920, 1080], display_size=[1920, 1080], debug_mode=0):
        super().__init__(kmodel_path, model_input_size, rgb888p_size, debug_mode)
        self.kmodel_path = kmodel_path
        self.model_input_size = model_input_size
        self.rgb888p_size = [ALIGN_UP(rgb888p_size[0], 16), rgb888p_size[1]]
        self.display_size = [ALIGN_UP(display_size[0], 16), display_size[1]]
        self.debug_mode = debug_mode
        self.ai2d = Ai2d(debug_mode)
        self.ai2d.set_ai2d_dtype(nn.ai2d_format.NCHW_FMT, nn.ai2d_format.NCHW_FMT, np.uint8, np.uint8)

    def config_preprocess(self, det, input_image_size=None):
        with ScopedTiming("set preprocess config", self.debug_mode > 0):
            ai2d_input_size = input_image_size if input_image_size else self.rgb888p_size
            x, y, w, h = map(lambda x: int(round(x, 0)), det[:4])
            self.ai2d.crop(x, y, w, h)
            self.ai2d.resize(nn.interp_method.tf_bilinear, nn.interp_mode.half_pixel)
            self.ai2d.build([1, 3, ai2d_input_size[1], ai2d_input_size[0]],
                            [1, 3, self.model_input_size[1], self.model_input_size[0]])

    def postprocess(self, results):
        with ScopedTiming("postprocess", self.debug_mode > 0):
            post_ret = aidemo.eye_gaze_post_process(results)
            return post_ret[0], post_ret[1]


class FaceLandMarkApp(AIBase):
    def __init__(self, kmodel_path, model_input_size, rgb888p_size=[1920, 1080], display_size=[1920, 1080], debug_mode=0):
        super().__init__(kmodel_path, model_input_size, rgb888p_size, debug_mode)
        self.kmodel_path = kmodel_path
        self.model_input_size = model_input_size
        self.rgb888p_size = [ALIGN_UP(rgb888p_size[0], 16), rgb888p_size[1]]
        self.display_size = [ALIGN_UP(display_size[0], 16), display_size[1]]
        self.debug_mode = debug_mode
        self.matrix_dst = None
        self.ai2d = Ai2d(debug_mode)
        self.ai2d.set_ai2d_dtype(nn.ai2d_format.NCHW_FMT, nn.ai2d_format.NCHW_FMT, np.uint8, np.uint8)

    def config_preprocess(self, det, input_image_size=None):
        with ScopedTiming("set preprocess config", self.debug_mode > 0):
            ai2d_input_size = input_image_size if input_image_size else self.rgb888p_size
            self.matrix_dst = self.get_affine_matrix(det)
            affine_matrix = [self.matrix_dst[0][0], self.matrix_dst[0][1], self.matrix_dst[0][2],
                             self.matrix_dst[1][0], self.matrix_dst[1][1], self.matrix_dst[1][2]]
            self.ai2d.affine(nn.interp_method.cv2_bilinear, 0, 0, 127, 1, affine_matrix)
            self.ai2d.build([1, 3, ai2d_input_size[1], ai2d_input_size[0]],
                            [1, 3, self.model_input_size[1], self.model_input_size[0]])

    def postprocess(self, results):
        with ScopedTiming("postprocess", self.debug_mode > 0):
            pred = results[0]
            half_input_len = self.model_input_size[0] // 2
            pred = pred.flatten()
            for i in range(len(pred)):
                pred[i] += (pred[i] + 1) * half_input_len
            matrix_dst_inv = aidemo.invert_affine_transform(self.matrix_dst)
            matrix_dst_inv = matrix_dst_inv.flatten()
            half_out_len = len(pred) // 2
            for kp_id in range(half_out_len):
                old_x = pred[kp_id * 2]
                old_y = pred[kp_id * 2 + 1]
                new_x = old_x * matrix_dst_inv[0] + old_y * matrix_dst_inv[1] + matrix_dst_inv[2]
                new_y = old_x * matrix_dst_inv[3] + old_y * matrix_dst_inv[4] + matrix_dst_inv[5]
                pred[kp_id * 2] = new_x
                pred[kp_id * 2 + 1] = new_y
            return pred

    def get_affine_matrix(self, bbox):
        with ScopedTiming("get_affine_matrix", self.debug_mode > 1):
            x1, y1, w, h = map(lambda x: int(round(x, 0)), bbox[:4])
            scale_ratio = (self.model_input_size[0]) / (max(w, h) * 1.5)
            cx = (x1 + w / 2) * scale_ratio
            cy = (y1 + h / 2) * scale_ratio
            half_input_len = self.model_input_size[0] / 2
            matrix_dst = np.zeros((2, 3), dtype=np.float)
            matrix_dst[0, 0] = scale_ratio
            matrix_dst[0, 1] = 0
            matrix_dst[0, 2] = half_input_len - cx
            matrix_dst[1, 0] = 0
            matrix_dst[1, 1] = scale_ratio
            matrix_dst[1, 2] = half_input_len - cy
            return matrix_dst


class FatigueState:
    """单张人脸的疲劳状态累计（多脸时每个目标一份状态）。"""

    def __init__(self):
        self.gaze_bad_streak = 0
        self.mar_high_streak = 0
        self.last_yawn_frame = -999999
        self.yawn_events = []
        self.mar_ema = YAWN_MAR_EMA_INIT
        self._mar_hist = []

    def update(self, frame_id, pitch, yaw, mar):
        g = gaze_offset_config
        pitch_deg = abs(math.degrees(pitch))
        yaw_deg = abs(math.degrees(yaw))
        gaze_bad = (pitch_deg > g.pitch_deg_limit) or (yaw_deg > g.yaw_deg_limit)
        if gaze_bad:
            self.gaze_bad_streak += 1
        else:
            self.gaze_bad_streak = 0

        gaze_fatigue = self.gaze_bad_streak >= g.hold_frames

        self._mar_hist.append(mar)
        if len(self._mar_hist) > YAWN_RING_LEN:
            self._mar_hist.pop(0)
        mar_floor = min(self._mar_hist)
        opening_span = mar - mar_floor
        opening_ok = (len(self._mar_hist) >= YAWN_RING_LEN) and (opening_span >= YAWN_MAR_OPENING_RANGE)

        a = YAWN_MAR_EMA_ALPHA
        ema_prev = self.mar_ema
        burst_soft = (mar > YAWN_MAR_THRESHOLD) and ((mar - ema_prev) > YAWN_MAR_SUSTAIN_DELTA)
        mar_high = opening_ok and burst_soft
        self.mar_ema = (1.0 - a) * ema_prev + a * mar
        if mar_high:
            self.mar_high_streak += 1
        else:
            self.mar_high_streak = 0

        if self.mar_high_streak >= YAWN_MIN_FRAMES and (frame_id - self.last_yawn_frame) >= YAWN_COOLDOWN_FRAMES:
            self.yawn_events.append(time.ticks_ms())
            self.last_yawn_frame = frame_id
            self.mar_high_streak = 0

        now_ms = time.ticks_ms()
        kept = []
        for t in self.yawn_events:
            if time.ticks_diff(now_ms, t) <= YAWN_WINDOW_MS:
                kept.append(t)
        self.yawn_events = kept
        yawn_fatigue = len(self.yawn_events) >= YAWN_COUNT_FOR_FATIGUE

        fatigued = gaze_fatigue or yawn_fatigue
        return fatigued, gaze_fatigue, yawn_fatigue, pitch_deg, yaw_deg, mar


class DriverFatigueMonitor:
    """人脸检测 + 注视 + 关键点，输出疲劳判断。"""

    def __init__(self, face_det_kmodel, eye_gaze_kmodel, face_landmark_kmodel, det_input_size, eye_gaze_input_size,
                 landmark_input_size, anchors, confidence_threshold=0.25, nms_threshold=0.3,
                 rgb888p_size=[1920, 1080], display_size=[1920, 1080], debug_mode=0, gaze_config=None):
        if gaze_config is not None:
            set_gaze_offset_config(config=gaze_config)
        self.rgb888p_size = [ALIGN_UP(rgb888p_size[0], 16), rgb888p_size[1]]
        self.display_size = [ALIGN_UP(display_size[0], 16), display_size[1]]
        self.debug_mode = debug_mode
        self.frame_id = 0

        self.face_det = FaceDetApp(face_det_kmodel, model_input_size=det_input_size, anchors=anchors,
                                   confidence_threshold=confidence_threshold, nms_threshold=nms_threshold,
                                   rgb888p_size=self.rgb888p_size, display_size=self.display_size, debug_mode=0)
        self.eye_gaze = EyeGazeApp(eye_gaze_kmodel, model_input_size=eye_gaze_input_size,
                                   rgb888p_size=self.rgb888p_size, display_size=self.display_size)
        self.face_landmark = FaceLandMarkApp(face_landmark_kmodel, model_input_size=landmark_input_size,
                                             rgb888p_size=self.rgb888p_size, display_size=self.display_size)

        self.face_det.config_preprocess()

        # 仅绘制眼、嘴关键点：左/右眼轮廓、瞳孔、外唇、内唇（用于视线与哈欠相关区域）
        self.kp_groups_eyes_mouth = [
            ("eye_l", [35, 36, 33, 37, 39, 42, 40, 41], "contour"),
            ("eye_r", [89, 90, 87, 91, 93, 96, 94, 95], "contour"),
            ("pupil", [34, 88], "pupil"),
            ("lip_out", [52, 55, 56, 53, 59, 58, 61, 68, 67, 71, 63, 64], "contour"),
            ("lip_in", [65, 54, 60, 57, 69, 70, 62, 66], "contour"),
        ]
        # ARGB：左眼青绿、右眼天蓝、瞳孔亮白、外唇珊瑚、内唇玫红（高对比且统一在冷色+唇暖色）
        self.kp_color_argb = [
            (255, 80, 230, 255),
            (255, 120, 210, 255),
            (255, 255, 255, 245),
            (255, 255, 130, 150),
            (255, 255, 95, 125),
        ]
        self._fatigue_states = []

    def run(self, input_np):
        self.frame_id += 1
        det_boxes = self.face_det.run(input_np)
        n = len(det_boxes) if det_boxes else 0
        while len(self._fatigue_states) < n:
            self._fatigue_states.append(FatigueState())
        while len(self._fatigue_states) > n:
            self._fatigue_states.pop()

        eye_gaze_res = []
        landmark_res = []
        fatigue_info = []

        for i in range(n):
            det_box = det_boxes[i]
            self.eye_gaze.config_preprocess(det_box)
            pitch, yaw = self.eye_gaze.run(input_np)

            self.face_landmark.config_preprocess(det_box)
            pred = self.face_landmark.run(input_np)
            mar = _mouth_inner_mar_106(pred)

            st = self._fatigue_states[i]
            fatigued, gaze_f, yawn_f, pd, yd, marv = st.update(self.frame_id, pitch, yaw, mar)

            eye_gaze_res.append((pitch, yaw))
            landmark_res.append(pred)
            fatigue_info.append({
                "fatigued": fatigued,
                "gaze_fatigue": gaze_f,
                "yawn_fatigue": yawn_f,
                "pitch_deg": pd,
                "yaw_deg": yd,
                "mar": marv,
                "yawn_count_window": len(st.yawn_events),
            })

        return det_boxes, eye_gaze_res, landmark_res, fatigue_info

    def _draw_fatigue_osd_text(self, pl, gaze_alert, yawn_alert, has_face):
        """参照 draw_string_advanced 在 OSD 上绘制两项状态（最后调用以保证压在最上层）。"""
        pl.osd_img.draw_string_advanced(12, 6, 28, "疲劳驾驶监测", color=(230, 95, 125))
        if not has_face:
            pl.osd_img.draw_string_advanced(12, 44, 24, "视线注意力: -- (无人脸)", color=(150, 155, 165))
            pl.osd_img.draw_string_advanced(12, 76, 24, "哈欠检测: --", color=(150, 155, 165))
            return
        gtxt = "视线注意力: 异常(视线偏移)" if gaze_alert else "视线注意力: 正常"
        gc = (255, 95, 100) if gaze_alert else (85, 210, 165)
        pl.osd_img.draw_string_advanced(12, 44, 24, gtxt, color=gc)
        ytxt = "哈欠检测: 疲劳" if yawn_alert else "哈欠检测: 正常"
        yc = (255, 175, 85) if yawn_alert else (85, 210, 165)
        pl.osd_img.draw_string_advanced(12, 76, 24, ytxt, color=yc)

    def draw_result(self, pl, dets, eye_gaze_res, landmark_res, fatigue_info):
        pl.osd_img.clear()
        dw = self.display_size[0]
        if not dets:
            self._draw_fatigue_osd_text(pl, False, False, False)
            return

        draw_img_np = np.zeros((self.display_size[1], dw, 4), dtype=np.uint8)
        draw_img = image.Image(dw, self.display_size[1], image.ARGB8888,
                               alloc=image.ALLOC_REF, data=draw_img_np)

        for pred in landmark_res:
            for gi, (_name, indices, kind) in enumerate(self.kp_groups_eyes_mouth):
                color_argb = self.kp_color_argb[gi]
                pts = []
                for real_kp_index in indices:
                    x, y = pred[real_kp_index * 2], pred[real_kp_index * 2 + 1]
                    x = int(x * dw // self.rgb888p_size[0])
                    y = int(y * self.display_size[1] // self.rgb888p_size[1])
                    pts.append((x, y))
                if kind == "pupil":
                    for x0, y0 in pts:
                        draw_img.draw_circle(x0, y0, 3, color_argb, 1)
                else:
                    color = np.array(color_argb, dtype=np.uint8)
                    pts_arr = np.array(pts)
                    aidemo.contours(draw_img_np, pts_arr, -1, color, 3, 8)

        pl.osd_img.copy_from(draw_img)

        for det, gaze_ret, finfo in zip(dets, eye_gaze_res, fatigue_info):
            pitch, yaw = gaze_ret
            length = dw / 2
            x, y, w, h = map(lambda x: int(round(x, 0)), det[:4])
            x = x * dw // self.rgb888p_size[0]
            y = y * self.display_size[1] // self.rgb888p_size[1]
            w = w * dw // self.rgb888p_size[0]
            h = h * self.display_size[1] // self.rgb888p_size[1]
            center_x = (x + w / 2.0)
            center_y = (y + h / 2.0)
            dx = -length * math.sin(pitch) * math.cos(yaw)
            target_x = int(center_x + dx)
            dy = -length * math.sin(yaw)
            target_y = int(center_y + dy)

            # 注视箭头：金色阶（亮金 / 深金 / 古铜金）
            if finfo["fatigued"]:
                arr_color = (255, 218, 165, 32)
            elif finfo["gaze_fatigue"] or finfo["yawn_fatigue"]:
                arr_color = (255, 255, 195, 35)
            else:
                arr_color = (255, 255, 228, 72)

            pl.osd_img.draw_arrow(int(center_x), int(center_y), target_x, target_y,
                                  color=arr_color, size=30, thickness=2)

        gaze_alert = any(f["gaze_fatigue"] for f in fatigue_info)
        yawn_alert = any(f["yawn_fatigue"] for f in fatigue_info)
        self._draw_fatigue_osd_text(pl, gaze_alert, yawn_alert, True)


if __name__ == "__main__":
    display_mode = "lcd"
    rgb888p_size = [1920, 1080]

    if display_mode == "hdmi":
        display_size = [1920, 1080]
    else:
        display_size = [800, 480]

    face_det_kmodel_path = "/sdcard/examples/kmodel/face_detection_320.kmodel"
    eye_gaze_kmodel_path = "/sdcard/examples/kmodel/eye_gaze.kmodel"
    face_landmark_kmodel_path = "/sdcard/examples/kmodel/face_landmark.kmodel"
    anchors_path = "/sdcard/examples/utils/prior_data_320.bin"

    face_det_input_size = [320, 320]
    eye_gaze_input_size = [448, 448]
    face_landmark_input_size = [192, 192]
    confidence_threshold = 0.5
    nms_threshold = 0.2
    anchor_len = 4200
    det_dim = 4
    anchors = np.fromfile(anchors_path, dtype=np.float)
    anchors = anchors.reshape((anchor_len, det_dim))

    pl = PipeLine(rgb888p_size=rgb888p_size, display_size=display_size, display_mode=display_mode)
    pl.create()
    # 视线偏移：默认已比旧版(22°/28°/4帧)更宽松；也可传 gaze_config=GazeOffsetConfig(...) 或之后调用
    # set_gaze_offset_config(pitch_deg_limit=38, yaw_deg_limit=48, hold_frames=6)
    mon = DriverFatigueMonitor(
        face_det_kmodel_path,
        eye_gaze_kmodel_path,
        face_landmark_kmodel_path,
        det_input_size=face_det_input_size,
        eye_gaze_input_size=eye_gaze_input_size,
        landmark_input_size=face_landmark_input_size,
        anchors=anchors,
        confidence_threshold=confidence_threshold,
        nms_threshold=nms_threshold,
        rgb888p_size=rgb888p_size,
        display_size=display_size,
    )
    uart2 = init_uart2()
    _prev_gaze_uart = False
    _prev_yawn_uart = False
    try:
        while True:
            os.exitpoint()
            with ScopedTiming("total", 1):
                img = pl.get_frame()
                det_boxes, eye_gaze_res, landmark_res, fatigue_info = mon.run(img)
                gaze_alert = any(f["gaze_fatigue"] for f in fatigue_info) if fatigue_info else False
                yawn_alert = any(f["yawn_fatigue"] for f in fatigue_info) if fatigue_info else False
                if gaze_alert and not _prev_gaze_uart:
                    uart2_send_line(uart2, UART_MSG_GAZE_OFFSET)
                if yawn_alert and not _prev_yawn_uart:
                    uart2_send_line(uart2, UART_MSG_YAWN_ALERT)
                _prev_gaze_uart = gaze_alert
                _prev_yawn_uart = yawn_alert
                mon.draw_result(pl, det_boxes, eye_gaze_res, landmark_res, fatigue_info)
                pl.show_image()
                gc.collect()
    except Exception as e:
        sys.print_exception(e)
    finally:
        uart2.deinit()
        mon.face_det.deinit()
        mon.eye_gaze.deinit()
        mon.face_landmark.deinit()
        pl.destroy()
