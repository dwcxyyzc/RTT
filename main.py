import time, os, sys
import gc

from media.sensor import Sensor, CAM_CHN_ID_0
from media.display import Display
from media.media import MediaManager
from machine import TOUCH


def _extend_sys_path():
    """保证可 import：封装代码内 app_*.py，以及上一级目录的 人脸注册.py / 人脸识别.py / libs。"""
    try:
        base = os.path.dirname(__file__)
    except Exception:
        base = ""
    seen = set(sys.path)
    to_add = []
    if base:
        to_add.append(base)
        s = base.rstrip("/")
        if "/" in s:
            parent = s.rsplit("/", 1)[0]
            if parent and parent != s:
                to_add.append(parent)
    if base:
        for suffix in ("/封装代码", "/apps"):
            extra = base + suffix
            if extra not in to_add:
                to_add.append(extra)
        try:
            parent_abs = os.path.dirname(os.path.abspath(base))
            behavior = os.path.join(parent_abs, "行为分析部分")
            if behavior not in to_add:
                to_add.append(behavior)
        except Exception:
            pass
    for p in to_add:
        if not p or p in seen:
            continue
        try:
            os.listdir(p)
        except Exception:
            continue
        sys.path.insert(0, p)
        seen.add(p)


_extend_sys_path()


def _in_rect(x, y, rect):
    rx, ry, rw, rh = rect
    return (rx <= x <= rx + rw) and (ry <= y <= ry + rh)


def _open_camera_display(sensor_id, display_mode):
    """打开 Sensor + Display + MediaManager。"""
    if display_mode == "VIRT":
        w, h, fps_n = 1920, 1080, 30
    elif display_mode == "LCD":
        w, h, fps_n = 800, 480, 60
    elif display_mode == "HDMI":
        w, h, fps_n = 1920, 1080, 30
    else:
        raise ValueError("未知 display_mode")

    try:
        gc.collect()
    except Exception:
        pass
    try:
        time.sleep_ms(200)
    except Exception:
        time.sleep(0.2)

    sensor = Sensor(id=sensor_id)
    sensor.reset()
    sensor.set_framesize(width=w, height=h, chn=CAM_CHN_ID_0)
    sensor.set_pixformat(Sensor.RGB565, chn=CAM_CHN_ID_0)

    if display_mode == "VIRT":
        Display.init(Display.VIRT, width=w, height=h, fps=fps_n)
    elif display_mode == "LCD":
        Display.init(Display.ST7701, width=w, height=h, to_ide=True)
    else:
        Display.init(Display.LT9611, width=w, height=h, to_ide=True)

    MediaManager.init()
    sensor.run()

    tp = None
    try:
        tp = TOUCH(0)
    except Exception as e:
        sys.print_exception(e)

    print("[PIPE] 摄像头/显示/媒体 已打开 (w=%d h=%d)" % (w, h))
    return sensor, tp, w, h


def _close_camera_display(sensor):
    """与 拍照保存.py 一致：先 Display 再 MediaManager，否则 VB 池错乱会出现 pool_id 异常。"""
    try:
        if sensor is not None:
            sensor.stop()
    except Exception:
        pass
    try:
        Display.deinit()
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
        MediaManager.deinit()
    except Exception:
        pass
    try:
        gc.collect()
    except Exception:
        pass
    try:
        time.sleep_ms(800)
    except Exception:
        time.sleep(0.8)
    print("[PIPE] 摄像头/显示/媒体 已关闭")


def _menu_one_frame(sensor, tp, w, h, debounce_ms, last_ms, latched_ref):
    """
    跑一帧菜单 UI，处理触摸。
    latched_ref: [latched_bool] 用列表模拟 nonlocal 以便调用方保持状态
    返回: None 继续菜单, 或 "exit"|"capture"|"register"|"recognize"|"recognize_pose"
    """
    btn_w = 340
    btn_h = 56
    gap = 10
    x0 = 30
    y0 = 52
    btn_capture = (x0, y0, btn_w, btn_h)
    btn_register = (x0, y0 + (btn_h + gap) * 1, btn_w, btn_h)
    btn_recognize = (x0, y0 + (btn_h + gap) * 2, btn_w, btn_h)
    btn_recognize_pose = (x0, y0 + (btn_h + gap) * 3, btn_w, btn_h)
    btn_exit = (x0, y0 + (btn_h + gap) * 4, btn_w, btn_h)

    def draw_btn(img_, rect, text, bg, fg=(255, 255, 255)):
        img_.draw_rectangle(rect[0], rect[1], rect[2], rect[3], color=bg, thickness=2, fill=True)
        img_.draw_string_advanced(rect[0] + 16, rect[1] + 18, 30, text, color=fg)

    os.exitpoint()
    img = sensor.snapshot(chn=CAM_CHN_ID_0)
    now = time.ticks_ms()

    img.draw_string_advanced(30, 18, 32, "课堂分析与无感考勤系统", color=(255, 0, 0))
    img.draw_string_advanced(max(8, w - 300), h - 26, 20, "当前：主菜单", color=(200, 255, 255))

    draw_btn(img, btn_capture, "1. 照片采集", (0, 140, 255))
    draw_btn(img, btn_register, "2. 人脸注册", (0, 200, 120))
    draw_btn(img, btn_recognize, "3. 考勤识别", (255, 140, 0))
    draw_btn(img, btn_recognize_pose, "4. 课堂监测", (180, 100, 255))
    draw_btn(img, btn_exit, "退出", (200, 0, 0))

    if tp is not None:
        p = tp.read(1)
        if p == ():
            latched_ref[0] = False
        else:
            if (not latched_ref[0]) and (time.ticks_diff(now, last_ms[0]) > debounce_ms):
                latched_ref[0] = True
                last_ms[0] = now
                point = p[0]
                tx, ty = int(point.x), int(point.y)

                if _in_rect(tx, ty, btn_exit):
                    return "exit"
                if _in_rect(tx, ty, btn_capture):
                    print("[MAIN] 已选择功能一：照片采集（共用管线，不重启 Display）")
                    return "capture"
                if _in_rect(tx, ty, btn_register):
                    print("[MAIN] 已选择功能二：人脸注册（不关摄像头）")
                    return "register"
                if _in_rect(tx, ty, btn_recognize):
                    print("[MAIN] 已选择功能三：考勤识别 run_shared（共用管线）")
                    return "recognize"
                if _in_rect(tx, ty, btn_recognize_pose):
                    print("[MAIN] 已选择功能四：课堂监测 run_shared_with_head_pose")
                    return "recognize_pose"

    Display.show_image(img)
    return None


def run_feature_face_register_root(sensor, w, h):
    """上一级目录 人脸注册.py：离线读图写库，结束后屏显 Success 再回主菜单。"""
    mod = __import__("人脸注册")
    mod.run(sensor=sensor, display_w=w, display_h=h)


def run_feature_face_recognition_shared(sensor, tp, w, h):
    """上一级目录 人脸识别.py：共用当前 Sensor/Display。"""
    mod = __import__("人脸识别")
    mod.run_shared(sensor, tp, w, h)


def run_feature_recognize_pose_shared(sensor, tp, w, h):
    """人脸识别 + face_forward 抬头判定，共用一次检测框，画面显示「识别,抬头」。"""
    mod = __import__("人脸识别")
    mod.run_shared_with_head_pose(sensor, tp, w, h)


def main():
    display_mode = "LCD"
    sensor_id = 2
    sensor = None

    try:
        sensor, tp, w, h = _open_camera_display(sensor_id, display_mode)
        debounce_ms = 300
        last_ms = [0]
        latched_ref = [False]
        fps = time.clock()

        while True:
            fps.tick()
            action = _menu_one_frame(sensor, tp, w, h, debounce_ms, last_ms, latched_ref)
            if action is None:
                continue
            if action == "exit":
                print("[MAIN] 退出")
                break

            if action == "capture":
                import app_capture

                app_capture.run_shared(sensor, tp, w, h)
                last_ms[0] = 0
                latched_ref[0] = False
                continue

            if action == "register":
                try:
                    print("[MAIN] 启动 人脸注册.py …")
                    run_feature_face_register_root(sensor, w, h)
                except ImportError as e:
                    print("[ERR] 无法导入 人脸注册 模块:", e)
                    print("[ERR] sys.path:", sys.path)
                    sys.print_exception(e)
                except Exception as e:
                    print("[ERR] 人脸注册 运行异常:", e)
                    try:
                        sys.print_exception(e)
                    except Exception:
                        pass
                try:
                    import nncase_runtime as nn

                    nn.shrink_memory_pool()
                except Exception:
                    pass
                try:
                    gc.collect()
                except Exception:
                    pass
                last_ms[0] = 0
                latched_ref[0] = False
                continue

            if action == "recognize":
                try:
                    print("[MAIN] 启动 人脸识别.py run_shared …")
                    run_feature_face_recognition_shared(sensor, tp, w, h)
                except ImportError as e:
                    print("[ERR] 无法导入 人脸识别 模块:", e)
                    print("[ERR] sys.path:", sys.path)
                    sys.print_exception(e)
                except Exception as e:
                    print("[ERR] 人脸识别 运行异常:", e)
                    try:
                        sys.print_exception(e)
                    except Exception:
                        pass
                try:
                    import nncase_runtime as nn

                    nn.shrink_memory_pool()
                except Exception:
                    pass
                try:
                    gc.collect()
                except Exception:
                    pass
                last_ms[0] = 0
                latched_ref[0] = False
                continue

            if action == "recognize_pose":
                try:
                    print("[MAIN] 启动 人脸识别 run_shared_with_head_pose …")
                    run_feature_recognize_pose_shared(sensor, tp, w, h)
                except ImportError as e:
                    print("[ERR] 无法导入 人脸识别/face_forward 模块:", e)
                    print("[ERR] sys.path:", sys.path)
                    sys.print_exception(e)
                except Exception as e:
                    print("[ERR] 识别+抬头 运行异常:", e)
                    try:
                        sys.print_exception(e)
                    except Exception:
                        pass
                try:
                    import nncase_runtime as nn

                    nn.shrink_memory_pool()
                except Exception:
                    pass
                try:
                    gc.collect()
                except Exception:
                    pass
                last_ms[0] = 0
                latched_ref[0] = False
                continue

    finally:
        if sensor is not None:
            _close_camera_display(sensor)


if __name__ == "__main__":
    main()
