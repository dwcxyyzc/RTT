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
import aidemo
import random
import gc
import sys

# ========== 抬头 / 低头 判定调参区（仅逻辑与阈值，与模型路径无关）==========
# 使用姿态欧拉角判别人脸在竖直方向的“抬头 / 低头”两态；立方体绘制仍用原 R，此处只读 eular。
#
# HEAD_PITCH_EULER_INDEX：用于俯仰的欧拉角分量下标，与 FacePoseApp.rotation_matrix_to_euler_angles
#   返回顺序 [pitch, yaw, roll] 一致时取 0。若实测抬头低头反了，可先改 HEAD_PITCH_UP_WHEN_ABOVE_SPLIT，
#   仍不对再尝试改为 1 或 2（个别坐标系下俯仰可能落在其它轴）。
HEAD_PITCH_EULER_INDEX = 0

# ---------- 课堂抬头率（推荐）：抬头区间大、仅明显低头才记为低头 ----------
# True：用「低头线」非对称判定——不低于该线一律算抬头，只有俯仰明显低到线以下才算低头（利于统计抬头率）。
# False：用下方对称分界 HEAD_PITCH_SPLIT_DEG（中线两侧各占一半那种）。
HEAD_PITCH_CLASSROOM_MODE = True

# 低头判定线（度）：课堂模式下，pitch 低于该值才判为「低头」；高于等于该值均为「抬头」。
# 数值越「小」（越负），低头越难触发、抬头占比越大；数值调大则低头更容易出现。
# 请结合 OSD 俯仰实测标定：趴桌/看手机与平视各约多少度。
HEAD_PITCH_LOOKDOWN_ENTER_DEG = -18.0

# 低头线滞回（度）：在低头线附近防抖；0 关闭。
HEAD_PITCH_LOOKDOWN_HYST_DEG = 5.0

# False：pitch 越小越低头（常见）；若现场相反则 True（改为 pitch 大于 +LOOKDOWN_ENTER 才判低头）。
HEAD_PITCH_LOOKDOWN_INVERT = False

# ---------- 对称分界（仅 HEAD_PITCH_CLASSROOM_MODE = False 时生效）----------
# HEAD_PITCH_SPLIT_DEG：俯仰角分界（度）。与 HEAD_PITCH_UP_WHEN_ABOVE_SPLIT 配合：
#   当 HEAD_PITCH_UP_WHEN_ABOVE_SPLIT 为 True 时，pitch >= 分界 判为抬头，否则判为低头；
#   为 False 时，pitch <= 分界 判为抬头，否则判为低头。
HEAD_PITCH_SPLIT_DEG = 8.0

# HEAD_PITCH_HYST_DEG：对称模式滞回（度）；0 表示关闭滞回。
HEAD_PITCH_HYST_DEG = 4.0

# HEAD_PITCH_UP_WHEN_ABOVE_SPLIT：True 表示俯仰角大于等于分界更偏「抬头」（常见于 pitch 增大对应抬头）。
HEAD_PITCH_UP_WHEN_ABOVE_SPLIT = True

HEAD_LABEL_UP = "抬头"
HEAD_LABEL_DOWN = "低头"

# 是否在 OSD 上显示抬头/低头判定（与 main.py 一致优先用 draw_string_advanced）
HEAD_STATE_DRAW_ON_OSD = True

# 状态文字字号、颜色（RGB，与 main.py 中 draw_string_advanced 用法一致）
HEAD_STATE_TEXT_SIZE = 22
HEAD_STATE_TEXT_COLOR = (0, 255, 0)

# 是否在文字中附带俯仰角数值（便于现场确认阈值）
HEAD_STATE_SHOW_PITCH_VALUE = True


def _classify_head_pitch_one(pitch, prev_label):
    """根据单个 pitch（度）与上一帧状态输出 HEAD_LABEL_UP / HEAD_LABEL_DOWN。"""
    up = HEAD_LABEL_UP
    down = HEAD_LABEL_DOWN
    if HEAD_PITCH_CLASSROOM_MODE:
        t = HEAD_PITCH_LOOKDOWN_ENTER_DEG
        h = HEAD_PITCH_LOOKDOWN_HYST_DEG
        if not HEAD_PITCH_LOOKDOWN_INVERT:
            # pitch 越小越低头：仅明显低于「低头线」为低头，其余为抬头（抬头区间大）
            if h <= 0 or prev_label is None:
                return down if pitch < t else up
            if prev_label == up:
                return down if pitch < (t - h) else up
            return up if pitch > (t + h) else down
        else:
            # pitch 越大越低头
            if h <= 0 or prev_label is None:
                return down if pitch > t else up
            if prev_label == up:
                return down if pitch > (t + h) else up
            return up if pitch < (t - h) else down
    s = HEAD_PITCH_SPLIT_DEG
    h = HEAD_PITCH_HYST_DEG
    if HEAD_PITCH_UP_WHEN_ABOVE_SPLIT:
        if h <= 0 or prev_label is None:
            return up if pitch >= s else down
        if prev_label == up:
            return down if pitch < (s - h) else up
        return up if pitch >= (s + h) else down
    else:
        if h <= 0 or prev_label is None:
            return up if pitch <= s else down
        if prev_label == up:
            return down if pitch > (s + h) else up
        return up if pitch <= (s - h) else down


def _osd_draw_text_advanced(img, x, y, size, text, color):
    """与 信息注册考勤部分/main.py 一致：优先 draw_string_advanced，否则回退 draw_string。"""
    if hasattr(img, "draw_string_advanced"):
        img.draw_string_advanced(int(x), int(y), int(size), text, color=color)
    elif hasattr(img, "draw_string"):
        img.draw_string(int(x), int(y), text, color=color + (255,) if len(color) == 3 else color)


# 自定义人脸检测任务类
class FaceDetApp(AIBase):
    def __init__(self,kmodel_path,model_input_size,anchors,confidence_threshold=0.25,nms_threshold=0.3,rgb888p_size=[1280,720],display_size=[1920,1080],debug_mode=0):
        super().__init__(kmodel_path,model_input_size,rgb888p_size,debug_mode)
        # kmodel路径
        self.kmodel_path=kmodel_path
        # 检测模型输入分辨率
        self.model_input_size=model_input_size
        # 置信度阈值
        self.confidence_threshold=confidence_threshold
        # nms阈值
        self.nms_threshold=nms_threshold
        self.anchors=anchors
        # sensor给到AI的图像分辨率，宽16字节对齐
        self.rgb888p_size=[ALIGN_UP(rgb888p_size[0],16),rgb888p_size[1]]
        # 视频输出VO分辨率，宽16字节对齐
        self.display_size=[ALIGN_UP(display_size[0],16),display_size[1]]
        # debug模式
        self.debug_mode=debug_mode
        # 实例化Ai2d，用于实现模型预处理
        self.ai2d=Ai2d(debug_mode)
        # 设置Ai2d的输入输出格式和类型
        self.ai2d.set_ai2d_dtype(nn.ai2d_format.NCHW_FMT,nn.ai2d_format.NCHW_FMT,np.uint8, np.uint8)

    # 配置预处理操作，这里使用了pad和resize，Ai2d支持crop/shift/pad/resize/affine，具体代码请打开/sdcard/app/libs/AI2D.py查看
    def config_preprocess(self,input_image_size=None):
        with ScopedTiming("set preprocess config",self.debug_mode > 0):
            # 初始化ai2d预处理配置，默认为sensor给到AI的尺寸，可以通过设置input_image_size自行修改输入尺寸
            ai2d_input_size=input_image_size if input_image_size else self.rgb888p_size
            # 计算padding参数，并设置padding预处理
            self.ai2d.pad(self.get_pad_param(), 0, [104,117,123])
            # 设置resize预处理
            self.ai2d.resize(nn.interp_method.tf_bilinear, nn.interp_mode.half_pixel)
            # 构建预处理流程,参数为预处理输入tensor的shape和预处理输出的tensor的shape
            self.ai2d.build([1,3,ai2d_input_size[1],ai2d_input_size[0]],[1,3,self.model_input_size[1],self.model_input_size[0]])

    # 自定义后处理，results是模型输出的array列表，这里使用了aidemo库的face_det_post_process接口
    def postprocess(self,results):
        with ScopedTiming("postprocess",self.debug_mode > 0):
            res = aidemo.face_det_post_process(self.confidence_threshold,self.nms_threshold,self.model_input_size[0],self.anchors,self.rgb888p_size,results)
            if len(res)==0:
                return res
            else:
                return res[0]

    # 计算padding参数
    def get_pad_param(self):
        dst_w = self.model_input_size[0]
        dst_h = self.model_input_size[1]
        # 计算最小的缩放比例，等比例缩放
        ratio_w = dst_w / self.rgb888p_size[0]
        ratio_h = dst_h / self.rgb888p_size[1]
        if ratio_w < ratio_h:
            ratio = ratio_w
        else:
            ratio = ratio_h
        new_w = (int)(ratio * self.rgb888p_size[0])
        new_h = (int)(ratio * self.rgb888p_size[1])
        dw = (dst_w - new_w) / 2
        dh = (dst_h - new_h) / 2
        top = (int)(round(0))
        bottom = (int)(round(dh * 2 + 0.1))
        left = (int)(round(0))
        right = (int)(round(dw * 2 - 0.1))
        return [0,0,0,0,top, bottom, left, right]

# 自定义人脸姿态任务类
class FacePoseApp(AIBase):
    def __init__(self,kmodel_path,model_input_size,rgb888p_size=[1920,1080],display_size=[1920,1080],debug_mode=0):
        super().__init__(kmodel_path,model_input_size,rgb888p_size,debug_mode)
        # kmodel路径
        self.kmodel_path=kmodel_path
        # 人脸姿态模型输入分辨率
        self.model_input_size=model_input_size
        # sensor给到AI的图像分辨率，宽16字节对齐
        self.rgb888p_size=[ALIGN_UP(rgb888p_size[0],16),rgb888p_size[1]]
        # 视频输出VO分辨率，宽16字节对齐
        self.display_size=[ALIGN_UP(display_size[0],16),display_size[1]]
        # debug模式
        self.debug_mode=debug_mode
        # 实例化Ai2d，用于实现模型预处理
        self.ai2d=Ai2d(debug_mode)
        # 设置Ai2d的输入输出格式和类型
        self.ai2d.set_ai2d_dtype(nn.ai2d_format.NCHW_FMT,nn.ai2d_format.NCHW_FMT,np.uint8, np.uint8)

    # 配置预处理操作，这里使用了affine，Ai2d支持crop/shift/pad/resize/affine，具体代码请打开/sdcard/app/libs/AI2D.py查看
    def config_preprocess(self,det,input_image_size=None):
        with ScopedTiming("set preprocess config",self.debug_mode > 0):
            # 初始化ai2d预处理配置，默认为sensor给到AI的尺寸，可以通过设置input_image_size自行修改输入尺寸
            ai2d_input_size=input_image_size if input_image_size else self.rgb888p_size
            # 计算affine矩阵并设置affine预处理
            matrix_dst = self.get_affine_matrix(det)
            self.ai2d.affine(nn.interp_method.cv2_bilinear,0, 0, 127, 1,matrix_dst)
            # 构建预处理流程,参数为预处理输入tensor的shape和预处理输出的tensor的shape
            self.ai2d.build([1,3,ai2d_input_size[1],ai2d_input_size[0]],[1,3,self.model_input_size[1],self.model_input_size[0]])

    # 自定义后处理，results是模型输出的array列表，计算欧拉角
    def postprocess(self,results):
        with ScopedTiming("postprocess",self.debug_mode > 0):
            R,eular = self.get_euler(results[0][0])
            return R,eular

    def get_affine_matrix(self,bbox):
        # 获取仿射矩阵，用于将边界框映射到模型输入空间
        with ScopedTiming("get_affine_matrix", self.debug_mode > 1):
            # 设置缩放因子
            factor = 2.7
            # 从边界框提取坐标和尺寸
            x1, y1, w, h = map(lambda x: int(round(x, 0)), bbox[:4])
            # 模型输入大小
            edge_size = self.model_input_size[1]
            # 平移距离，使得模型输入空间的中心对准原点
            trans_distance = edge_size / 2.0
            # 计算边界框中心点的坐标
            center_x = x1 + w / 2.0
            center_y = y1 + h / 2.0
            # 计算最大边长
            maximum_edge = factor * (h if h > w else w)
            # 计算缩放比例
            scale = edge_size * 2.0 / maximum_edge
            # 计算平移参数
            cx = trans_distance - scale * center_x
            cy = trans_distance - scale * center_y
            # 创建仿射矩阵
            affine_matrix = [scale, 0, cx, 0, scale, cy]
            return affine_matrix

    def rotation_matrix_to_euler_angles(self,R):
        # 将旋转矩阵（3x3 矩阵）转换为欧拉角（pitch、yaw、roll）
        # 计算 sin(yaw)
        sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
        if sy < 1e-6:
            # 若 sin(yaw) 过小，说明 pitch 接近 ±90 度
            pitch = np.arctan2(-R[1, 2], R[1, 1]) * 180 / np.pi
            yaw = np.arctan2(-R[2, 0], sy) * 180 / np.pi
            roll = 0
        else:
            # 计算 pitch、yaw、roll 的角度
            pitch = np.arctan2(R[2, 1], R[2, 2]) * 180 / np.pi
            yaw = np.arctan2(-R[2, 0], sy) * 180 / np.pi
            roll = np.arctan2(R[1, 0], R[0, 0]) * 180 / np.pi
        return [pitch,yaw,roll]

    def get_euler(self,data):
        # 获取旋转矩阵和欧拉角
        R = data[:3, :3].copy()
        eular = self.rotation_matrix_to_euler_angles(R)
        return R,eular

# 人脸姿态任务类
class FacePose:
    def __init__(self,face_det_kmodel,face_pose_kmodel,det_input_size,pose_input_size,anchors,confidence_threshold=0.25,nms_threshold=0.3,rgb888p_size=[1280,720],display_size=[1920,1080],debug_mode=0,skip_face_det=False):
        # 人脸检测模型路径
        self.face_det_kmodel=face_det_kmodel
        # 人脸姿态模型路径
        self.face_pose_kmodel=face_pose_kmodel
        # 人脸检测模型输入分辨率
        self.det_input_size=det_input_size
        # 人脸姿态模型输入分辨率
        self.pose_input_size=pose_input_size
        # anchors
        self.anchors=anchors
        # 置信度阈值
        self.confidence_threshold=confidence_threshold
        # nms阈值
        self.nms_threshold=nms_threshold
        # sensor给到AI的图像分辨率，宽16字节对齐
        self.rgb888p_size=[ALIGN_UP(rgb888p_size[0],16),rgb888p_size[1]]
        # 视频输出VO分辨率，宽16字节对齐
        self.display_size=[ALIGN_UP(display_size[0],16),display_size[1]]
        # debug_mode模式
        self.debug_mode=debug_mode
        # skip_face_det=True：不加载人脸检测模型，仅姿态；外部用同一次检测结果调用 run_pose_for_dets（与识别共用检测）
        self.face_det=None
        if not skip_face_det:
            self.face_det=FaceDetApp(self.face_det_kmodel,model_input_size=self.det_input_size,anchors=self.anchors,confidence_threshold=self.confidence_threshold,nms_threshold=self.nms_threshold,rgb888p_size=self.rgb888p_size,display_size=self.display_size,debug_mode=0)
            self.face_det.config_preprocess()
        self.face_pose=FacePoseApp(self.face_pose_kmodel,model_input_size=self.pose_input_size,rgb888p_size=self.rgb888p_size,display_size=self.display_size)
        # 抬头/低头滞回：与人脸序号对齐，人数变化时在下一次 get_head_pitch_states 里重建
        self._head_pitch_prev_labels = []

    # run函数
    def run(self,input_np):
        if self.face_det is None:
            raise ValueError("FacePose(skip_face_det=True) 请使用 run_pose_for_dets(input_np, det_boxes)")
        # 人脸检测
        det_boxes=self.face_det.run(input_np)
        pose_res=[]
        for det_box in det_boxes:
            # 对检测到的每一个人脸做人脸姿态估计
            self.face_pose.config_preprocess(det_box)
            R,eular=self.face_pose.run(input_np)
            pose_res.append((R,eular))
        return det_boxes,pose_res

    def run_pose_for_dets(self,input_np,det_boxes):
        """仅做人脸姿态（使用外部已有人脸框，不再跑检测）。det_boxes 与 FaceRecognition.run 的检测框格式一致。"""
        pose_res=[]
        for det_box in det_boxes:
            self.face_pose.config_preprocess(det_box)
            R,eular=self.face_pose.run(input_np)
            pose_res.append((R,eular))
        return pose_res

    def get_head_pitch_states(self, pose_res):
        """
        根据 pose_res 中每人欧拉角判定抬头/低头。
        返回 list，每项为 (状态字符串, 用于判定的俯仰角数值)，与 pose_res 顺序一致。
        """
        n = len(pose_res)
        if n != len(self._head_pitch_prev_labels):
            self._head_pitch_prev_labels = [None] * n
        out = []
        for i in range(n):
            eular = pose_res[i][1]
            pitch = eular[HEAD_PITCH_EULER_INDEX]
            prev = self._head_pitch_prev_labels[i]
            st = _classify_head_pitch_one(pitch, prev)
            self._head_pitch_prev_labels[i] = st
            out.append((st, pitch))
        return out

    # 绘制人脸姿态角效果
    def draw_result(self, pl, dets, pose_res, head_states=None):
        pl.osd_img.clear()
        # 未传入时仅在需要画 OSD 文字时内部判定一次，避免与外部重复调用导致滞回加倍
        if head_states is None and HEAD_STATE_DRAW_ON_OSD and dets and pose_res:
            head_states = self.get_head_pitch_states(pose_res)
        if dets:
            draw_img_np = np.zeros((self.display_size[1],self.display_size[0],4),dtype=np.uint8)
            draw_img=image.Image(self.display_size[0], self.display_size[1], image.ARGB8888,alloc=image.ALLOC_REF,data=draw_img_np)
            line_color = np.array([255, 0, 0 ,255],dtype=np.uint8)    #bgra
            for i,det in enumerate(dets):
                # （1）获取人脸姿态矩阵和欧拉角
                projections,center_point = self.build_projection_matrix(det)
                R,euler = pose_res[i]
                # （2）遍历人脸投影矩阵的关键点，进行投影，并将结果画在图像上
                first_points = []
                second_points = []
                for pp in range(8):
                    sum_x, sum_y = 0.0, 0.0
                    for cc in range(3):
                        sum_x += projections[pp][cc] * R[cc][0]
                        sum_y += projections[pp][cc] * (-R[cc][1])
                    center_x,center_y = center_point[0],center_point[1]
                    x = (sum_x + center_x) / self.rgb888p_size[0] * self.display_size[0]
                    y = (sum_y + center_y) / self.rgb888p_size[1] * self.display_size[1]
                    x = max(0, min(x, self.display_size[0]))
                    y = max(0, min(y, self.display_size[1]))
                    if pp < 4:
                        first_points.append((x, y))
                    else:
                        second_points.append((x, y))
                first_points = np.array(first_points,dtype=np.float)
                aidemo.polylines(draw_img_np,first_points,True,line_color,2,8,0)
                second_points = np.array(second_points,dtype=np.float)
                aidemo.polylines(draw_img_np,second_points,True,line_color,2,8,0)
                for ll in range(4):
                    x0, y0 = int(first_points[ll][0]),int(first_points[ll][1])
                    x1, y1 = int(second_points[ll][0]),int(second_points[ll][1])
                    draw_img.draw_line(x0, y0, x1, y1, color = (255, 0, 0 ,255), thickness = 2)
                if HEAD_STATE_DRAW_ON_OSD and head_states is not None and i < len(head_states):
                    label, pitch = head_states[i]
                    x1b, y1b, wb, hb = map(lambda x: int(round(x, 0)), det[:4])
                    sx = self.display_size[0] / float(self.rgb888p_size[0])
                    sy = self.display_size[1] / float(self.rgb888p_size[1])
                    tx = int(x1b * sx)
                    ty = int(y1b * sy) - 6
                    tx = max(8, min(tx, self.display_size[0] - 80))
                    ty = max(8, ty)
                    if HEAD_STATE_SHOW_PITCH_VALUE:
                        try:
                            pv = float(pitch)
                            txt = "%s %.1f" % (label, pv)
                        except Exception:
                            txt = "%s %s" % (label, str(pitch))
                    else:
                        txt = label
                    _osd_draw_text_advanced(
                        draw_img,
                        tx,
                        ty,
                        HEAD_STATE_TEXT_SIZE,
                        txt,
                        HEAD_STATE_TEXT_COLOR,
                    )
            pl.osd_img.copy_from(draw_img)

    def _cube_wireframe_lines_display(self,det,pose_item):
        """返回显示屏坐标下的立方体线框线段列表，每项为 (x0,y0,x1,y1) 浮点。"""
        R=pose_item[0]
        projections,center_point=self.build_projection_matrix(det)
        first_points=[]
        second_points=[]
        for pp in range(8):
            sum_x,sum_y=0.0,0.0
            for cc in range(3):
                sum_x+=projections[pp][cc]*R[cc][0]
                sum_y+=projections[pp][cc]*(-R[cc][1])
            center_x,center_y=center_point[0],center_point[1]
            x=(sum_x+center_x)/self.rgb888p_size[0]*self.display_size[0]
            y=(sum_y+center_y)/self.rgb888p_size[1]*self.display_size[1]
            x=max(0,min(x,self.display_size[0]))
            y=max(0,min(y,self.display_size[1]))
            if pp<4:
                first_points.append((x,y))
            else:
                second_points.append((x,y))
        lines=[]
        for k in range(4):
            a=first_points[k]
            b=first_points[(k+1)%4]
            lines.append((a[0],a[1],b[0],b[1]))
        for k in range(4):
            a=second_points[k]
            b=second_points[(k+1)%4]
            lines.append((a[0],a[1],b[0],b[1]))
        for k in range(4):
            a=first_points[k]
            b=second_points[k]
            lines.append((a[0],a[1],b[0],b[1]))
        return lines

    def draw_combined_on_view_image(self,img,dets,pose_res,head_states,recg_results):
        """
        在 sensor.snapshot 的 RGB565 画面上绘制与 draw_result 相同的姿态立方体线框，
        并在框上方显示「人脸识别结果,抬头状态」（逗号分隔，与菜单/人脸识别共用 Display）。
        recg_results 与 dets 顺序一致；pose_res/head_states 与 dets 顺序一致。
        """
        if not dets:
            return
        n=len(dets)
        for i in range(n):
            det=dets[i]
            if pose_res is not None and i<len(pose_res):
                for x0,y0,x1,y1 in self._cube_wireframe_lines_display(det,pose_res[i]):
                    try:
                        img.draw_line(int(x0),int(y0),int(x1),int(y1),color=(255,0,0),thickness=2)
                    except Exception:
                        try:
                            img.draw_line(int(x0),int(y0),int(x1),int(y1),color=(255,0,0))
                        except Exception:
                            pass
            recg=recg_results[i] if recg_results is not None and i<len(recg_results) else "unknown"
            if head_states is not None and i<len(head_states):
                label,pitch=head_states[i]
                if HEAD_STATE_SHOW_PITCH_VALUE:
                    try:
                        hp="%s %.1f"%(label,float(pitch))
                    except Exception:
                        hp="%s %s"%(label,str(pitch))
                else:
                    hp=label
            else:
                hp="--"
            txt="%s,%s"%(recg,hp)
            x1b,y1b,w_,h_=map(lambda x:int(round(x,0)),det[:4])
            sx=self.display_size[0]/float(self.rgb888p_size[0])
            sy=self.display_size[1]/float(self.rgb888p_size[1])
            tx=int(x1b*sx)
            ty=max(8,int(y1b*sy)-8)
            tx=max(8,min(tx,self.display_size[0]-120))
            try:
                img.draw_string_advanced(tx,ty,24,txt,color=(255,255,0))
            except Exception:
                pass

    def build_projection_matrix(self,det):
        x1, y1, w, h = map(lambda x: int(round(x, 0)), det[:4])
        # 计算边界框中心坐标
        center_x = x1 + w / 2.0
        center_y = y1 + h / 2.0
        # 定义后部（rear）和前部（front）的尺寸和深度
        rear_width = 0.5 * w
        rear_height = 0.5 * h
        rear_depth = 0
        factor = np.sqrt(2.0)
        front_width = factor * rear_width
        front_height = factor * rear_height
        front_depth = factor * rear_width  # 使用宽度来计算深度，也可以使用高度，取决于需求
        # 定义立方体的顶点坐标
        temp = [
            [-rear_width, -rear_height, rear_depth],
            [-rear_width, rear_height, rear_depth],
            [rear_width, rear_height, rear_depth],
            [rear_width, -rear_height, rear_depth],
            [-front_width, -front_height, front_depth],
            [-front_width, front_height, front_depth],
            [front_width, front_height, front_depth],
            [front_width, -front_height, front_depth]
        ]
        projections = np.array(temp)
        # 返回投影矩阵和中心坐标
        return projections, (center_x, center_y)


if __name__=="__main__":
    # 显示模式，默认"hdmi",可以选择"hdmi"和"lcd"
    display_mode="lcd"
    # k230保持不变，k230d可调整为[640,360]
    rgb888p_size = [1920, 1080]

    if display_mode=="hdmi":
        display_size=[1920,1080]
    else:
        display_size=[800,480]
    # 人脸检测模型路径
    face_det_kmodel_path="/sdcard/examples/kmodel/face_detection_320.kmodel"
    # 人脸姿态模型路径
    face_pose_kmodel_path="/sdcard/examples/kmodel/face_pose.kmodel"
    # 其它参数
    anchors_path="/sdcard/examples/utils/prior_data_320.bin"
    face_det_input_size=[320,320]
    face_pose_input_size=[120,120]
    confidence_threshold=0.5
    nms_threshold=0.2
    anchor_len=4200
    det_dim=4
    anchors = np.fromfile(anchors_path, dtype=np.float)
    anchors = anchors.reshape((anchor_len,det_dim))

    # 初始化PipeLine，只关注传给AI的图像分辨率，显示的分辨率
    pl=PipeLine(rgb888p_size=rgb888p_size,display_size=display_size,display_mode=display_mode)
    pl.create()
    fp=FacePose(face_det_kmodel_path,face_pose_kmodel_path,det_input_size=face_det_input_size,pose_input_size=face_pose_input_size,anchors=anchors,confidence_threshold=confidence_threshold,nms_threshold=nms_threshold,rgb888p_size=rgb888p_size,display_size=display_size)
    try:
        while True:
            os.exitpoint()
            with ScopedTiming("total",1):
                img=pl.get_frame()                      # 获取当前帧
                det_boxes,pose_res=fp.run(img)          # 推理当前帧
                head_states=fp.get_head_pitch_states(pose_res)
                fp.draw_result(pl,det_boxes,pose_res,head_states)
                pl.show_image()                         # 展示推理效果
                gc.collect()
    except Exception as e:
        sys.print_exception(e)
    finally:
        if fp.face_det is not None:
            fp.face_det.deinit()
        fp.face_pose.deinit()
        pl.destroy()
