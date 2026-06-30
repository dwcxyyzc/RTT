from libs.PipeLine import PipeLine, ScopedTiming
from libs.AIBase import AIBase
from libs.AI2D import Ai2d
import os
import ujson
from media.media import *
from media.sensor import CAM_CHN_ID_0
from media.display import Display
from time import *
import nncase_runtime as nn
import ulab.numpy as np
import time
import image
import aidemo
import random
import gc
import sys
import math
from machine import UART, FPIOA

# 串口上报：UART2，115200（与官方示例一致：11=TX，12=RX）
_UART2_TX_PIN = 11
_UART2_RX_PIN = 12
UART_MSG_LOW_HEAD_ALERT = "warning\n"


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


# ---------- 功能三（仅识别）/ 功能四（识别+朝向）性能调参 ----------
#
# 卡顿常见原因（K230 上尤其明显）：
# 1) 每轮推理要做整帧 to_rgb888 + 转置 + copy，内存带宽大；
# 2) 每人脸：检测框后还要特征网络，功能四再加「每人一次」姿态网络，人脸一多 NPU 时间线性涨；
# 3) gc.collect / shrink_memory_pool 过频会整段停顿，看起来像卡死。
#
FACE_INFER_EVERY_N_FRAMES = 3
# 人脸库 .bin 最多加载个数；bin 多主要拖慢比对循环与占内存
FACE_DB_MAX_BIN_FILES = 40
# 每帧最多处理几个人脸（检测框与五官点同时截断）；功能三/四共用，改 2 更省算力
FACE_MAX_FACES_PER_FRAME = 3
# 每第几次「推理」才 gc.collect 一次（1=每次推理后都 gc，易顿；建议 2～4）
FACE_GC_EVERY_N_INFER = 3
# 非推理帧隔多少帧 gc 一次；0=预览阶段不主动 gc，减少随机卡顿
FACE_GC_IDLE_EVERY_N_FRAMES = 0
# nncase shrink：0=主循环不调（退出时仍会 shrink），避免周期性长停顿
FACE_NN_SHRINK_EVERY_N_FRAMES = 0


def _draw_attendance_stats_on_view(img, attended_count, total_students):
    """与 main 主菜单相同位置与样式的出勤率、已签到人数（可选叠加在预览帧上）。"""
    if total_students is None or total_students <= 0:
        return
    try:
        ac = int(attended_count)
        ts = int(total_students)
        if ts <= 0:
            return
        rate = (float(ac) / float(ts)) * 100.0
    except Exception:
        return
    if rate >= 90.0:
        rate_color = (0, 255, 0)
    elif rate >= 70.0:
        rate_color = (255, 255, 0)
    else:
        rate_color = (255, 0, 0)
    img.draw_string_advanced(350, 18, 32, "出勤率: {:.1f}%".format(rate), color=rate_color)
    img.draw_string_advanced(400, 50, 24, "{}/{} 人".format(ac, ts), color=(220, 220, 220))


def _identity_from_recg(recg_str):
    """从识别结果字符串解析已注册身份键；unknown 或无法解析则返回 None。"""
    if recg_str is None:
        return None
    try:
        s = str(recg_str).strip()
    except Exception:
        return None
    if not s:
        return None
    if s == "unknown" or s.lower() == "unknown":
        return None
    if s.startswith("name:"):
        rest = s[5:].strip()
        if not rest:
            return None
        parts = rest.split(None, 1)
        return parts[0] if parts else None
    return s


def _current_attended_count(attended_count, get_attended_count):
    """优先用回调取实时人数（与主程序全局同步），否则用传入的静态整数。"""
    if get_attended_count is not None:
        try:
            return int(get_attended_count())
        except Exception:
            pass
    try:
        if attended_count is None:
            return 0
        return int(attended_count)
    except Exception:
        return 0


def _face_runtime_gc(do_infer, infer_idx, frame_i, idle_gc_every_n):
    """推理后按「第几次推理」节流 gc；预览阶段按帧节流。infer_idx 仅在 do_infer 时递增。"""
    if do_infer:
        n = FACE_GC_EVERY_N_INFER
        if n > 0 and (infer_idx % n) == 0:
            try:
                gc.collect()
            except Exception:
                pass
        return
    if idle_gc_every_n and idle_gc_every_n > 0 and (frame_i % idle_gc_every_n) == 0:
        try:
            gc.collect()
        except Exception:
            pass


def _snapshot_to_rgb888_chw(img):
    """与菜单/拍照同一路 sensor.snapshot 的图 → CHW RGB888，供 FaceRecognition.run。"""
    img_data_rgb888 = img.to_rgb888()
    img_hwc = img_data_rgb888.to_numpy_ref()
    shape = img_hwc.shape
    img_tmp = img_hwc.reshape((shape[0] * shape[1], shape[2]))
    img_tmp_trans = img_tmp.transpose()
    img_res = img_tmp_trans.copy()
    return img_res.reshape((1, shape[2], shape[0], shape[1]))

# 自定义人脸检测任务类
class FaceDetApp(AIBase):
    def __init__(self,kmodel_path,model_input_size,anchors,confidence_threshold=0.25,nms_threshold=0.3,rgb888p_size=[1920,1080],display_size=[1920,1080],debug_mode=0):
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
                return res,res
            else:
                return res[0],res[1]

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

# 自定义人脸注册任务类
class FaceRegistrationApp(AIBase):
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
        # debug模式
        self.debug_mode=debug_mode
        # 标准5官
        self.umeyama_args_112 = [
            38.2946 , 51.6963 ,
            73.5318 , 51.5014 ,
            56.0252 , 71.7366 ,
            41.5493 , 92.3655 ,
            70.7299 , 92.2041
        ]
        self.ai2d=Ai2d(debug_mode)
        self.ai2d.set_ai2d_dtype(nn.ai2d_format.NCHW_FMT,nn.ai2d_format.NCHW_FMT,np.uint8, np.uint8)

    # 配置预处理操作，这里使用了affine，Ai2d支持crop/shift/pad/resize/affine，具体代码请打开/sdcard/app/libs/AI2D.py查看
    def config_preprocess(self,landm,input_image_size=None):
        with ScopedTiming("set preprocess config",self.debug_mode > 0):
            ai2d_input_size=input_image_size if input_image_size else self.rgb888p_size
            # 计算affine矩阵，并设置仿射变换预处理
            affine_matrix = self.get_affine_matrix(landm)
            self.ai2d.affine(nn.interp_method.cv2_bilinear,0, 0, 127, 1,affine_matrix)
            # 构建预处理流程,参数为预处理输入tensor的shape和预处理输出的tensor的shape
            self.ai2d.build([1,3,ai2d_input_size[1],ai2d_input_size[0]],[1,3,self.model_input_size[1],self.model_input_size[0]])

    # 自定义后处理
    def postprocess(self,results):
        with ScopedTiming("postprocess",self.debug_mode > 0):
            return results[0][0]

    def svd22(self,a):
        # svd
        s = [0.0, 0.0]
        u = [0.0, 0.0, 0.0, 0.0]
        v = [0.0, 0.0, 0.0, 0.0]
        s[0] = (math.sqrt((a[0] - a[3]) ** 2 + (a[1] + a[2]) ** 2) + math.sqrt((a[0] + a[3]) ** 2 + (a[1] - a[2]) ** 2)) / 2
        s[1] = abs(s[0] - math.sqrt((a[0] - a[3]) ** 2 + (a[1] + a[2]) ** 2))
        v[2] = math.sin((math.atan2(2 * (a[0] * a[1] + a[2] * a[3]), a[0] ** 2 - a[1] ** 2 + a[2] ** 2 - a[3] ** 2)) / 2) if \
        s[0] > s[1] else 0
        v[0] = math.sqrt(1 - v[2] ** 2)
        v[1] = -v[2]
        v[3] = v[0]
        u[0] = -(a[0] * v[0] + a[1] * v[2]) / s[0] if s[0] != 0 else 1
        u[2] = -(a[2] * v[0] + a[3] * v[2]) / s[0] if s[0] != 0 else 0
        u[1] = (a[0] * v[1] + a[1] * v[3]) / s[1] if s[1] != 0 else -u[2]
        u[3] = (a[2] * v[1] + a[3] * v[3]) / s[1] if s[1] != 0 else u[0]
        v[0] = -v[0]
        v[2] = -v[2]
        return u, s, v

    def image_umeyama_112(self,src):
        # 使用Umeyama算法计算仿射变换矩阵
        SRC_NUM = 5
        SRC_DIM = 2
        src_mean = [0.0, 0.0]
        dst_mean = [0.0, 0.0]
        for i in range(0,SRC_NUM * 2,2):
            src_mean[0] += src[i]
            src_mean[1] += src[i + 1]
            dst_mean[0] += self.umeyama_args_112[i]
            dst_mean[1] += self.umeyama_args_112[i + 1]
        src_mean[0] /= SRC_NUM
        src_mean[1] /= SRC_NUM
        dst_mean[0] /= SRC_NUM
        dst_mean[1] /= SRC_NUM
        src_demean = [[0.0, 0.0] for _ in range(SRC_NUM)]
        dst_demean = [[0.0, 0.0] for _ in range(SRC_NUM)]
        for i in range(SRC_NUM):
            src_demean[i][0] = src[2 * i] - src_mean[0]
            src_demean[i][1] = src[2 * i + 1] - src_mean[1]
            dst_demean[i][0] = self.umeyama_args_112[2 * i] - dst_mean[0]
            dst_demean[i][1] = self.umeyama_args_112[2 * i + 1] - dst_mean[1]
        A = [[0.0, 0.0], [0.0, 0.0]]
        for i in range(SRC_DIM):
            for k in range(SRC_DIM):
                for j in range(SRC_NUM):
                    A[i][k] += dst_demean[j][i] * src_demean[j][k]
                A[i][k] /= SRC_NUM
        T = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        U, S, V = self.svd22([A[0][0], A[0][1], A[1][0], A[1][1]])
        T[0][0] = U[0] * V[0] + U[1] * V[2]
        T[0][1] = U[0] * V[1] + U[1] * V[3]
        T[1][0] = U[2] * V[0] + U[3] * V[2]
        T[1][1] = U[2] * V[1] + U[3] * V[3]
        scale = 1.0
        src_demean_mean = [0.0, 0.0]
        src_demean_var = [0.0, 0.0]
        for i in range(SRC_NUM):
            src_demean_mean[0] += src_demean[i][0]
            src_demean_mean[1] += src_demean[i][1]
        src_demean_mean[0] /= SRC_NUM
        src_demean_mean[1] /= SRC_NUM
        for i in range(SRC_NUM):
            src_demean_var[0] += (src_demean_mean[0] - src_demean[i][0]) * (src_demean_mean[0] - src_demean[i][0])
            src_demean_var[1] += (src_demean_mean[1] - src_demean[i][1]) * (src_demean_mean[1] - src_demean[i][1])
        src_demean_var[0] /= SRC_NUM
        src_demean_var[1] /= SRC_NUM
        scale = 1.0 / (src_demean_var[0] + src_demean_var[1]) * (S[0] + S[1])
        T[0][2] = dst_mean[0] - scale * (T[0][0] * src_mean[0] + T[0][1] * src_mean[1])
        T[1][2] = dst_mean[1] - scale * (T[1][0] * src_mean[0] + T[1][1] * src_mean[1])
        T[0][0] *= scale
        T[0][1] *= scale
        T[1][0] *= scale
        T[1][1] *= scale
        return T

    def get_affine_matrix(self,sparse_points):
        # 获取affine变换矩阵
        with ScopedTiming("get_affine_matrix", self.debug_mode > 1):
            # 使用Umeyama算法计算仿射变换矩阵
            matrix_dst = self.image_umeyama_112(sparse_points)
            matrix_dst = [matrix_dst[0][0],matrix_dst[0][1],matrix_dst[0][2],
                          matrix_dst[1][0],matrix_dst[1][1],matrix_dst[1][2]]
            return matrix_dst

# 人脸识别任务类
class FaceRecognition:
    def __init__(self,face_det_kmodel,face_reg_kmodel,det_input_size,reg_input_size,database_dir,anchors,confidence_threshold=0.25,nms_threshold=0.3,face_recognition_threshold=0.75,rgb888p_size=[1280,720],display_size=[1920,1080],debug_mode=0,max_register_face=None):
        # 人脸检测模型路径
        self.face_det_kmodel=face_det_kmodel
        # 人脸识别模型路径
        self.face_reg_kmodel=face_reg_kmodel
        # 人脸检测模型输入分辨率
        self.det_input_size=det_input_size
        # 人脸识别模型输入分辨率
        self.reg_input_size=reg_input_size
        self.database_dir=database_dir
        # anchors
        self.anchors=anchors
        # 置信度阈值
        self.confidence_threshold=confidence_threshold
        # nms阈值
        self.nms_threshold=nms_threshold
        self.face_recognition_threshold=face_recognition_threshold
        # sensor给到AI的图像分辨率，宽16字节对齐
        self.rgb888p_size=[ALIGN_UP(rgb888p_size[0],16),rgb888p_size[1]]
        # 视频输出VO分辨率，宽16字节对齐
        self.display_size=[ALIGN_UP(display_size[0],16),display_size[1]]
        # debug_mode模式
        self.debug_mode=debug_mode
        self.max_register_face = max_register_face if max_register_face is not None else FACE_DB_MAX_BIN_FILES
        self.feature_num = 128                        # 人脸识别特征维度
        self.valid_register_face = 0                  # 已注册人脸数
        self.db_name= []
        self.db_data= []
        self.face_det=FaceDetApp(self.face_det_kmodel,model_input_size=self.det_input_size,anchors=self.anchors,confidence_threshold=self.confidence_threshold,nms_threshold=self.nms_threshold,rgb888p_size=self.rgb888p_size,display_size=self.display_size,debug_mode=0)
        self.face_reg=FaceRegistrationApp(self.face_reg_kmodel,model_input_size=self.reg_input_size,rgb888p_size=self.rgb888p_size,display_size=self.display_size)
        self.face_det.config_preprocess()
        # 人脸数据库初始化
        self.database_init()

    # run函数
    def run(self,input_np):
        # 执行人脸检测
        det_boxes, landms = self.face_det.run(input_np)
        recg_res = []
        if landms is None:
            return det_boxes, recg_res
        mf = FACE_MAX_FACES_PER_FRAME
        if mf > 0:
            try:
                n_lm = len(landms)
            except Exception:
                n_lm = 0
            try:
                n_det = len(det_boxes) if det_boxes is not None else 0
            except Exception:
                n_det = 0
            if n_lm > mf:
                landms = landms[:mf]
            if n_det > mf and det_boxes is not None:
                det_boxes = det_boxes[:mf]
        for landm in landms:
            # 针对每个人脸五官点，推理得到人脸特征，并计算特征在数据库中相似度
            self.face_reg.config_preprocess(landm)
            feature = self.face_reg.run(input_np)
            res = self.database_search(feature)
            recg_res.append(res)
        return det_boxes, recg_res

    def database_init(self):
        # 数据初始化：特征在入库时即单位化，避免 database_search 里反复 /= 破坏内存中的向量（原实现会越算越错并易引发异常/卡死）
        with ScopedTiming("database_init", self.debug_mode > 1):
            db_file_list = os.listdir(self.database_dir)
            for db_file in db_file_list:
                if not db_file.endswith('.bin'):
                    continue
                if self.valid_register_face >= self.max_register_face:
                    break
                full_db_file = self.database_dir + db_file
                with open(full_db_file, 'rb') as f:
                    data = f.read()
                feat = np.frombuffer(data, dtype=np.float).copy()
                nrm = float(np.linalg.norm(feat))
                if nrm < 1e-12:
                    continue
                feat = feat * (1.0 / nrm)
                self.db_data.append(feat)
                name = db_file.split('.')[0]
                self.db_name.append(name)
                self.valid_register_face += 1

    def database_reset(self):
        # 数据库清空
        with ScopedTiming("database_reset", self.debug_mode > 1):
            print("database clearing...")
            self.db_name = []
            self.db_data = []
            self.valid_register_face = 0
            print("database clear Done!")

    def database_search(self,feature):
        # 数据库查询（不原地修改 feature / db_data，避免破坏模型输出缓冲与库内向量）
        with ScopedTiming("database_search", self.debug_mode > 1):
            v_id = -1
            v_score_max = 0.0
            n = self.valid_register_face
            if n <= 0:
                return 'unknown'
            nf = float(np.linalg.norm(feature))
            if nf < 1e-12:
                return 'unknown'
            inv_nf = 1.0 / nf
            for i in range(n):
                # db_data[i] 已为单位向量：dot(f/|f|, u) = dot(f,u)/|f|
                v_score = float(np.dot(feature, self.db_data[i]) * inv_nf) / 2.0 + 0.5
                if v_score > v_score_max:
                    v_score_max = v_score
                    v_id = i
            if v_id == -1:
                # 数据库中无人脸
                return 'unknown'
            elif v_score_max < self.face_recognition_threshold:
                # 小于人脸识别阈值，未识别
                return 'unknown'
            else:
                # 识别成功
                result = 'name: {}'.format(self.db_name[v_id],v_score_max)
                return result

    # 绘制识别结果
    def draw_result(self,pl,dets,recg_results):
        pl.osd_img.clear()
        if dets:
            for i,det in enumerate(dets):
                # （1）画人脸框
                x1, y1, w, h = map(lambda x: int(round(x, 0)), det[:4])
                x1 = x1 * self.display_size[0]//self.rgb888p_size[0]
                y1 = y1 * self.display_size[1]//self.rgb888p_size[1]
                w =  w * self.display_size[0]//self.rgb888p_size[0]
                h = h * self.display_size[1]//self.rgb888p_size[1]
                pl.osd_img.draw_rectangle(x1,y1, w, h, color=(255,0, 0, 255), thickness = 4)
                # （2）写人脸识别结果
                recg_text = recg_results[i]
                pl.osd_img.draw_string_advanced(x1,y1,32,recg_text,color=(255, 255, 0, 0))

    def draw_result_on_view_image(self, img, dets, recg_results):
        """在 sensor.snapshot 的 RGB565 画面上画框与文字（与主菜单共用 Display，不用 PipeLine）。"""
        if dets is None or recg_results is None:
            return
        try:
            n = len(dets)
        except Exception:
            return
        if n == 0:
            return
        for i in range(n):
            det = dets[i]
            x1, y1, w, h = map(lambda x: int(round(x, 0)), det[:4])
            x1 = x1 * self.display_size[0] // self.rgb888p_size[0]
            y1 = y1 * self.display_size[1] // self.rgb888p_size[1]
            w = w * self.display_size[0] // self.rgb888p_size[0]
            h = h * self.display_size[1] // self.rgb888p_size[1]
            img.draw_rectangle(x1, y1, w, h, color=(255, 0, 0), thickness=4, fill=False)
            recg_text = recg_results[i] if i < len(recg_results) else "unknown"
            img.draw_string_advanced(x1, y1, 28, recg_text, color=(255, 255, 0))


def run_shared(
    sensor,
    tp,
    display_w,
    display_h,
    face_det_kmodel_path="/sdcard/examples/kmodel/face_detection_320.kmodel",
    face_reg_kmodel_path="/sdcard/examples/kmodel/face_recognition.kmodel",
    anchors_path="/sdcard/examples/utils/prior_data_320.bin",
    database_dir="/sdcard/examples/utils/db/",
    face_det_input_size=None,
    face_reg_input_size=None,
    confidence_threshold=0.5,
    nms_threshold=0.2,
    face_recognition_threshold=0.75,
    anchor_len=4200,
    det_dim=4,
    cam_chn=CAM_CHN_ID_0,
    corner_status="当前：人脸识别",
    infer_every_n=None,
    gc_every_n=None,
    nn_shrink_every_n=None,
    max_db_bins=None,
    attended_count=None,
    total_students=None,
    get_attended_count=None,
    on_registered_recognized=None,
):
    """
    与 主程序 / app_capture 共用已打开的 Sensor、Display、MediaManager。
    不调用 PipeLine.create，避免重复初始化摄像头。
    infer_every_n：为 None 时用模块常量 FACE_INFER_EVERY_N_FRAMES；大于 1 时跳帧推理，中间帧仅重绘缓存结果。
    max_db_bins：最多加载的人脸 .bin 条数，None 用 FACE_DB_MAX_BIN_FILES。
    gc_every_n：覆盖「非推理帧」gc 间隔；推理后 gc 由 FACE_GC_EVERY_N_INFER 控制。
    attended_count / total_students：与主菜单同步的出勤统计；total_students>0 时在画面上方绘制。
    get_attended_count：可选无参函数，返回当前已出勤人数（用于实时刷新；优先于 attended_count）。
    on_registered_recognized：可选回调 identity_key(str)，在每次推理且识别到库内人员时调用（由主程序去重）。
    """
    if face_det_input_size is None:
        face_det_input_size = [320, 320]
    if face_reg_input_size is None:
        face_reg_input_size = [112, 112]

    rgb888p_size = [ALIGN_UP(display_w, 16), display_h]
    display_size = [display_w, display_h]

    anchors = np.fromfile(anchors_path, dtype=np.float).reshape((anchor_len, det_dim))
    fr = FaceRecognition(
        face_det_kmodel_path,
        face_reg_kmodel_path,
        det_input_size=face_det_input_size,
        reg_input_size=face_reg_input_size,
        database_dir=database_dir,
        anchors=anchors,
        confidence_threshold=confidence_threshold,
        nms_threshold=nms_threshold,
        face_recognition_threshold=face_recognition_threshold,
        rgb888p_size=rgb888p_size,
        display_size=display_size,
        max_register_face=max_db_bins,
    )

    debounce_ms = 300
    last_press_ms = 0
    touch_latched = False
    # 返回放左下，右下角留给「当前功能」提示
    btn_quit = (20, display_h - 68, 200, 56)
    fps = time.clock()
    frame_i = 0
    ie = infer_every_n if infer_every_n is not None else FACE_INFER_EVERY_N_FRAMES
    if ie < 1:
        ie = 1
    idle_gc_n = gc_every_n if gc_every_n is not None else FACE_GC_IDLE_EVERY_N_FRAMES
    nse = nn_shrink_every_n if nn_shrink_every_n is not None else FACE_NN_SHRINK_EVERY_N_FRAMES
    infer_ctr = 0
    infer_idx = 0
    last_det = []
    last_recg = []

    def in_rect(x, y, rect):
        rx, ry, rw, rh = rect
        return (rx <= x <= rx + rw) and (ry <= y <= ry + rh)

    try:
        while True:
            fps.tick()
            os.exitpoint()

            img = sensor.snapshot(chn=cam_chn)
            now = time.ticks_ms()

            if tp is not None:
                p = tp.read(1)
                if p == ():
                    touch_latched = False
                else:
                    if (not touch_latched) and (time.ticks_diff(now, last_press_ms) > debounce_ms):
                        touch_latched = True
                        point = p[0]
                        tx, ty = int(point.x), int(point.y)
                        if in_rect(tx, ty, btn_quit):
                            print("[人脸识别] 用户返回菜单")
                            return
                        last_press_ms = now

            do_infer = (ie <= 1) or (infer_ctr == 0)
            infer_ctr = (infer_ctr + 1) % ie

            input_np = None
            try:
                if do_infer:
                    infer_idx += 1
                    input_np = _snapshot_to_rgb888_chw(img)
                    with ScopedTiming("total", 0):
                        last_det, last_recg = fr.run(input_np)
                    if last_det is None:
                        last_det = []
                    if last_recg is None:
                        last_recg = []
                    if on_registered_recognized:
                        try:
                            for rec in last_recg:
                                ident = _identity_from_recg(rec)
                                if ident:
                                    on_registered_recognized(ident)
                        except Exception as e:
                            sys.print_exception(e)
                fr.draw_result_on_view_image(img, last_det, last_recg)
            except Exception as e:
                sys.print_exception(e)
            finally:
                if input_np is not None:
                    try:
                        del input_np
                    except Exception:
                        pass

            img.draw_rectangle(
                btn_quit[0], btn_quit[1], btn_quit[2], btn_quit[3],
                color=(200, 0, 0), thickness=2, fill=True,
            )
            img.draw_string_advanced(btn_quit[0] + 52, btn_quit[1] + 14, 26, "返回", color=(255, 255, 255))
            img.draw_string_advanced(4, 4, 22, "FPS: {}".format(fps.fps()), color=(255, 0, 0))
            if total_students is not None and total_students > 0:
                ac = _current_attended_count(attended_count, get_attended_count)
                _draw_attendance_stats_on_view(img, ac, total_students)
            if corner_status:
                img.draw_string_advanced(
                    max(8, display_w - 300), display_h - 26, 20, corner_status, color=(200, 255, 255)
                )

            Display.show_image(img)

            frame_i += 1
            _face_runtime_gc(do_infer, infer_idx, frame_i, idle_gc_n)
            if nse > 0 and (frame_i % nse) == 0:
                try:
                    nn.shrink_memory_pool()
                except Exception:
                    pass
    finally:
        try:
            fr.face_det.deinit()
        except Exception:
            pass
        try:
            fr.face_reg.deinit()
        except Exception:
            pass
        try:
            gc.collect()
        except Exception:
            pass
        try:
            nn.shrink_memory_pool()
        except Exception:
            pass


def _ensure_face_forward_path():
    """将上一级目录下的「行为分析部分」加入 sys.path，以便 import face_forward。"""
    try:
        d = os.path.dirname(os.path.abspath(__file__))
        root = os.path.dirname(d)
        bp = os.path.join(root, "行为分析部分")
        if bp not in sys.path:
            sys.path.insert(0, bp)
    except Exception:
        pass


def run_shared_with_head_pose(
    sensor,
    tp,
    display_w,
    display_h,
    face_det_kmodel_path="/sdcard/examples/kmodel/face_detection_320.kmodel",
    face_reg_kmodel_path="/sdcard/examples/kmodel/face_recognition.kmodel",
    face_pose_kmodel_path="/sdcard/examples/kmodel/face_pose.kmodel",
    anchors_path="/sdcard/examples/utils/prior_data_320.bin",
    database_dir="/sdcard/examples/utils/db/",
    face_det_input_size=None,
    face_reg_input_size=None,
    face_pose_input_size=None,
    confidence_threshold=0.5,
    nms_threshold=0.2,
    face_recognition_threshold=0.75,
    anchor_len=4200,
    det_dim=4,
    cam_chn=CAM_CHN_ID_0,
    corner_status="当前：识别+抬头",
    infer_every_n=None,
    gc_every_n=None,
    nn_shrink_every_n=None,
    max_db_bins=None,
    attended_count=None,
    total_students=None,
    get_attended_count=None,
    on_registered_recognized=None,
    low_head_alert_ms=5000,
):
    """
    与 run_shared 共用 Sensor/Display：同一次人脸检测结果做人脸识别 + 人脸朝向（face_forward），
    画面上用 face_forward 的立方体线框，文字为「识别结果,抬头状态」（逗号分隔）。
    infer_every_n：为 None 时用 FACE_INFER_EVERY_N_FRAMES；跳帧时仅重绘上一帧推理结果，避免每帧双模型压垮。
    max_db_bins：最多加载的人脸 .bin 条数，None 用 FACE_DB_MAX_BIN_FILES。
    attended_count / total_students：与主菜单同步的出勤统计；total_students>0 时在画面上方绘制。
    get_attended_count / on_registered_recognized：语义同 run_shared。
    low_head_alert_ms：同一检测槽位上连续「低头」达到该毫秒数且识别非 unknown 时，经 uart2_send_line 发送 UART_MSG_LOW_HEAD_ALERT。
    """
    _ensure_face_forward_path()
    import face_forward as ff

    if face_det_input_size is None:
        face_det_input_size = [320, 320]
    if face_reg_input_size is None:
        face_reg_input_size = [112, 112]
    if face_pose_input_size is None:
        face_pose_input_size = [120, 120]

    rgb888p_size = [ALIGN_UP(display_w, 16), display_h]
    display_size = [display_w, display_h]

    anchors = np.fromfile(anchors_path, dtype=np.float).reshape((anchor_len, det_dim))
    fr = FaceRecognition(
        face_det_kmodel_path,
        face_reg_kmodel_path,
        det_input_size=face_det_input_size,
        reg_input_size=face_reg_input_size,
        database_dir=database_dir,
        anchors=anchors,
        confidence_threshold=confidence_threshold,
        nms_threshold=nms_threshold,
        face_recognition_threshold=face_recognition_threshold,
        rgb888p_size=rgb888p_size,
        display_size=display_size,
        max_register_face=max_db_bins,
    )

    fp = ff.FacePose(
        face_det_kmodel_path,
        face_pose_kmodel_path,
        det_input_size=face_det_input_size,
        pose_input_size=face_pose_input_size,
        anchors=anchors,
        confidence_threshold=confidence_threshold,
        nms_threshold=nms_threshold,
        rgb888p_size=rgb888p_size,
        display_size=display_size,
        skip_face_det=True,
    )

    debounce_ms = 300
    last_press_ms = 0
    touch_latched = False
    btn_quit = (20, display_h - 68, 200, 56)
    fps = time.clock()
    frame_i = 0
    ie = infer_every_n if infer_every_n is not None else FACE_INFER_EVERY_N_FRAMES
    if ie < 1:
        ie = 1
    idle_gc_n = gc_every_n if gc_every_n is not None else FACE_GC_IDLE_EVERY_N_FRAMES
    nse = nn_shrink_every_n if nn_shrink_every_n is not None else FACE_NN_SHRINK_EVERY_N_FRAMES
    infer_ctr = 0
    infer_idx = 0
    last_det = []
    last_recg = []
    last_pose = []
    last_head = []

    LABEL_DOWN = ff.HEAD_LABEL_DOWN
    max_face_slots = FACE_MAX_FACES_PER_FRAME
    low_head_start_ms = [None] * max_face_slots
    low_head_alert_sent = [False] * max_face_slots

    def in_rect(x, y, rect):
        rx, ry, rw, rh = rect
        return (rx <= x <= rx + rw) and (ry <= y <= ry + rh)

    uart2 = None
    try:
        uart2 = init_uart2()
    except Exception as e:
        try:
            print("[UART2] init 失败:", e)
            sys.print_exception(e)
        except Exception:
            pass

    try:
        while True:
            fps.tick()
            os.exitpoint()

            img = sensor.snapshot(chn=cam_chn)
            now = time.ticks_ms()

            if tp is not None:
                p = tp.read(1)
                if p == ():
                    touch_latched = False
                else:
                    if (not touch_latched) and (time.ticks_diff(now, last_press_ms) > debounce_ms):
                        touch_latched = True
                        point = p[0]
                        tx, ty = int(point.x), int(point.y)
                        if in_rect(tx, ty, btn_quit):
                            print("[识别+抬头] 用户返回菜单")
                            return
                        last_press_ms = now

            do_infer = (ie <= 1) or (infer_ctr == 0)
            infer_ctr = (infer_ctr + 1) % ie

            input_np = None
            try:
                if do_infer:
                    infer_idx += 1
                    input_np = _snapshot_to_rgb888_chw(img)
                    with ScopedTiming("total", 0):
                        det_boxes, recg_res = fr.run(input_np)
                    if det_boxes is None:
                        det_boxes = []
                    if recg_res is None:
                        recg_res = []
                    last_det = det_boxes
                    last_recg = recg_res
                    last_pose = []
                    last_head = []
                    if len(det_boxes) > 0:
                        last_pose = fp.run_pose_for_dets(input_np, det_boxes)
                        last_head = fp.get_head_pitch_states(last_pose)
                    if on_registered_recognized:
                        try:
                            for rec in last_recg:
                                ident = _identity_from_recg(rec)
                                if ident:
                                    on_registered_recognized(ident)
                        except Exception as e:
                            sys.print_exception(e)
                fp.draw_combined_on_view_image(img, last_det, last_pose, last_head, last_recg)

                n_det = len(last_det)
                for j in range(n_det, max_face_slots):
                    low_head_start_ms[j] = None
                    low_head_alert_sent[j] = False
                if n_det == 0:
                    for j in range(max_face_slots):
                        low_head_start_ms[j] = None
                        low_head_alert_sent[j] = False
                else:
                    for fi in range(n_det):
                        rec_one = last_recg[fi] if fi < len(last_recg) else None
                        ident = _identity_from_recg(rec_one)
                        hs = last_head[fi] if fi < len(last_head) else None
                        st = hs[0] if hs else None
                        if st != LABEL_DOWN:
                            low_head_start_ms[fi] = None
                            low_head_alert_sent[fi] = False
                            continue
                        if ident is None:
                            low_head_start_ms[fi] = None
                            low_head_alert_sent[fi] = False
                            continue
                        if low_head_start_ms[fi] is None:
                            low_head_start_ms[fi] = now
                        if low_head_alert_sent[fi]:
                            continue
                        if time.ticks_diff(now, low_head_start_ms[fi]) >= low_head_alert_ms:
                            print("[识别+抬头] 连续低头告警:", ident)
                            if uart2 is not None:
                                try:
                                    uart2_send_line(uart2, UART_MSG_LOW_HEAD_ALERT)
                                except Exception as ue:
                                    try:
                                        print("[UART2] send 失败:", ue)
                                    except Exception:
                                        pass
                            low_head_alert_sent[fi] = True
            except Exception as e:
                sys.print_exception(e)
            finally:
                if input_np is not None:
                    try:
                        del input_np
                    except Exception:
                        pass

            img.draw_rectangle(
                btn_quit[0], btn_quit[1], btn_quit[2], btn_quit[3],
                color=(200, 0, 0), thickness=2, fill=True,
            )
            img.draw_string_advanced(btn_quit[0] + 52, btn_quit[1] + 14, 26, "返回", color=(255, 255, 255))
            img.draw_string_advanced(4, 4, 22, "FPS: {}".format(fps.fps()), color=(255, 0, 0))
            if total_students is not None and total_students > 0:
                ac = _current_attended_count(attended_count, get_attended_count)
                _draw_attendance_stats_on_view(img, ac, total_students)
            if corner_status:
                img.draw_string_advanced(
                    max(8, display_w - 300), display_h - 26, 20, corner_status, color=(200, 255, 255)
                )

            Display.show_image(img)

            frame_i += 1
            _face_runtime_gc(do_infer, infer_idx, frame_i, idle_gc_n)
            if nse > 0 and (frame_i % nse) == 0:
                try:
                    nn.shrink_memory_pool()
                except Exception:
                    pass
    finally:
        try:
            if uart2 is not None:
                uart2.deinit()
        except Exception:
            pass
        try:
            fr.face_det.deinit()
        except Exception:
            pass
        try:
            fr.face_reg.deinit()
        except Exception:
            pass
        try:
            fp.face_pose.deinit()
        except Exception:
            pass
        try:
            gc.collect()
        except Exception:
            pass
        try:
            nn.shrink_memory_pool()
        except Exception:
            pass


if __name__=="__main__":
    # 注意：执行人脸识别任务之前，需要先执行人脸注册任务进行人脸身份注册生成feature数据库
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
    # 人脸识别模型路径
    face_reg_kmodel_path="/sdcard/examples/kmodel/face_recognition.kmodel"
    # 其它参数
    anchors_path="/sdcard/examples/utils/prior_data_320.bin"
    database_dir ="/sdcard/examples/utils/db/"
    face_det_input_size=[320,320]
    face_reg_input_size=[112,112]
    confidence_threshold=0.5
    nms_threshold=0.2
    anchor_len=4200
    det_dim=4
    anchors = np.fromfile(anchors_path, dtype=np.float)
    anchors = anchors.reshape((anchor_len,det_dim))
    face_recognition_threshold = 0.75        # 人脸识别阈值

    # 初始化PipeLine，只关注传给AI的图像分辨率，显示的分辨率
    pl=PipeLine(rgb888p_size=rgb888p_size,display_size=display_size,display_mode=display_mode)
    pl.create()
    fr=FaceRecognition(face_det_kmodel_path,face_reg_kmodel_path,det_input_size=face_det_input_size,reg_input_size=face_reg_input_size,database_dir=database_dir,anchors=anchors,confidence_threshold=confidence_threshold,nms_threshold=nms_threshold,face_recognition_threshold=face_recognition_threshold,rgb888p_size=rgb888p_size,display_size=display_size)
    try:
        while True:
            os.exitpoint()
            with ScopedTiming("total", 1):
                img=pl.get_frame()                      # 获取当前帧
                det_boxes,recg_res=fr.run(img)          # 推理当前帧
                fr.draw_result(pl,det_boxes,recg_res)   # 绘制推理结果
                pl.show_image()                         # 展示推理效果
                gc.collect()
    except Exception as e:
        sys.print_exception(e)
    finally:
        fr.face_det.deinit()
        fr.face_reg.deinit()
        pl.destroy()
