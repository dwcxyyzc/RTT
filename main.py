import time, os, sys
import gc
import nncase_runtime as nn

from media.sensor import Sensor, CAM_CHN_ID_0
from media.display import Display
from media.media import MediaManager
from machine import TOUCH, RTC


# ====================== 固定配置 ======================
TOTAL_STUDENTS = 40
attended_count = 0
attendance_rate = 0.0

# 已识别且已计出勤的注册身份（与 .bin 文件名一致）；程序运行期间同一人只加一次
counted_identity_keys = set()

# ---------- 硬件 RTC（庐山派 / CanMV 用法与官方示例一致）----------
# rtc.init((年, 月, 日, 星期, 时, 分, 秒, 微秒))，星期：星期一=1 … 星期日=7
RTC_DEFAULT_DATETIME = (2026, 4, 14, 2, 12, 0, 0, 0)
# True：每次启动都把 RTC 写成 RTC_DEFAULT_DATETIME（演示/无电池时常用）
# False：尽量保留 RTC 里已有时间；仅当年份异常时才写入默认时间
RTC_FORCE_INIT_ON_BOOT = False

_rtc = None

def _rtc_open():
    global _rtc
    r = RTC()
    if RTC_FORCE_INIT_ON_BOOT:
        r.init(RTC_DEFAULT_DATETIME)
        print("[RTC] 已强制写入 RTC_DEFAULT_DATETIME:", r.datetime())
    else:
        try:
            dt = r.datetime()
            y = dt[0]
            if y < 2020 or y > 2037:
                r.init(RTC_DEFAULT_DATETIME)
                print("[RTC] 时钟未校时，已写入 RTC_DEFAULT_DATETIME:", r.datetime())
            else:
                print("[RTC] 使用芯片当前时间:", r.datetime())
        except Exception as e:
            r.init(RTC_DEFAULT_DATETIME)
            print("[RTC] 读取异常，已写入默认时间:", e, r.datetime())
    _rtc = r
    return r

def get_rtc_time_str():
    """界面显示用：YYYY-MM-DD HH:MM:SS"""
    if _rtc is None:
        return "--"
    try:
        dt = _rtc.datetime()
        # (年, 月, 日, 星期, 时, 分, 秒, 微秒/亚秒)
        return f"{dt[0]}-{dt[1]:02d}-{dt[2]:02d} {dt[4]:02d}:{dt[5]:02d}:{dt[6]:02d}"
    except Exception:
        return "--"

def _extend_sys_path():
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
    if display_mode == "VIRT":
        w, h, fps_n = 1920, 1080, 30
    elif display_mode == "LCD":
        w, h, fps_n = 800, 480, 60
    elif display_mode == "HDMI":
        w, h, fps_n = 1920, 1080, 30
    else:
        raise ValueError("未知 display_mode")

    gc.collect()
    time.sleep_ms(200)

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

    print(f"[INIT] 摄像头启动成功 {w}x{h}")
    return sensor, tp, w, h

def _close_camera_display(sensor):
    try:
        if sensor:
            sensor.stop()
    except:
        pass
    try:
        Display.deinit()
    except:
        pass
    try:
        MediaManager.deinit()
    except:
        pass
    gc.collect()
    time.sleep_ms(500)
    print("[EXIT] 资源已释放")

# ====================== 出勤率颜色 ======================
def get_attendance_color(rate):
    if rate >= 90:
        return (0, 255, 0)
    elif rate >= 70:
        return (255, 255, 0)
    else:
        return (255, 0, 0)

def _menu_one_frame(sensor, tp, w, h, debounce_ms, last_ms, latched_ref):
    global attended_count, attendance_rate

    btn_w = 340
    btn_h = 70
    gap = 14
    x0 = 30
    y0 = 70

    btn_capture = (x0, y0, btn_w, btn_h)
    btn_register = (x0, y0 + (btn_h + gap)*1, btn_w, btn_h)
    btn_recognize = (x0, y0 + (btn_h + gap)*2, btn_w, btn_h)
    btn_exit = (x0, y0 + (btn_h + gap)*3, btn_w, btn_h)

    def draw_btn(img_, rect, text, bg, fg=(255,255,255)):
        img_.draw_rectangle(rect[0], rect[1], rect[2], rect[3], color=bg, thickness=2, fill=True)
        img_.draw_string_advanced(rect[0]+16, rect[1]+18, 30, text, color=fg)

    os.exitpoint()
    img = sensor.snapshot(chn=CAM_CHN_ID_0)
    now = time.ticks_ms()

    attendance_rate = (attended_count / TOTAL_STUDENTS) * 100

    img.draw_string_advanced(30, 18, 32, "智能门禁打卡系统", color=(255,0,0))

    rate_color = get_attendance_color(attendance_rate)
    rate_str = f"出勤率: {attendance_rate:.1f}%"
    img.draw_string_advanced(350, 18, 32, rate_str, color=rate_color)

    count_str = f"{attended_count}/{TOTAL_STUDENTS} 人"
    img.draw_string_advanced(400, 50, 24, count_str, color=(220,220,220))

    time_str = get_rtc_time_str()
    img.draw_string_advanced(580, 18, 24, time_str, color=(255,255,255))

    img.draw_string_advanced(30, 400, 20, "重复识别不重复计数", color=(0,255,255))
    img.draw_string_advanced(w-200, h-26, 20, "主菜单", color=(200,255,255))

    draw_btn(img, btn_capture, "1. 拍照保存", (0,140,255))
    draw_btn(img, btn_register, "2. 人脸注册(离线)", (0,200,120))
    draw_btn(img, btn_recognize, "3. 人脸识别(实时)", (255,140,0))
    draw_btn(img, btn_exit, "退出", (200,0,0))

    if tp:
        p = tp.read(1)
        if not p:
            latched_ref[0] = False
        else:
            if not latched_ref[0] and time.ticks_diff(now, last_ms[0]) > debounce_ms:
                latched_ref[0] = True
                last_ms[0] = now
                tx, ty = int(p[0].x), int(p[0].y)
                if _in_rect(tx, ty, btn_exit):
                    return "exit"
                if _in_rect(tx, ty, btn_capture):
                    return "capture"
                if _in_rect(tx, ty, btn_register):
                    return "register"
                if _in_rect(tx, ty, btn_recognize):
                    return "recognize"

    Display.show_image(img)
    return None

def run_feature_face_register_root(sensor, w, h):
    try:
        mod = __import__("人脸注册")
        mod.run(sensor=sensor, display_w=w, display_h=h)
    except Exception as e:
        print("[ERR] 人脸注册失败:", e)

def _live_attended_count():
    """供人脸识别界面每帧读取当前全局已出勤人数。"""
    global attended_count
    return attended_count


def _on_registered_identity_recognized(identity_key):
    """库内人员首次识别成功时 +1；同一人重复出现不计（与主菜单说明一致）。"""
    global attended_count
    if not identity_key:
        return
    key = str(identity_key).strip()
    if not key:
        return
    if key in counted_identity_keys:
        return
    counted_identity_keys.add(key)
    if attended_count < TOTAL_STUDENTS:
        attended_count += 1
    print("[考勤] 识别到: {}，当前已出勤人数: {}".format(key, attended_count))


def run_feature_face_recognition_shared(sensor, tp, w, h):
    try:
        mod = __import__("人脸识别")
        mod.run_shared(
            sensor,
            tp,
            w,
            h,
            total_students=TOTAL_STUDENTS,
            get_attended_count=_live_attended_count,
            on_registered_recognized=_on_registered_identity_recognized,
        )
    except Exception as e:
        print("[ERR] 人脸识别失败:", e)

def main():
    display_mode = "LCD"
    sensor_id = 2
    sensor = None

    try:
        _rtc_open()
        sensor, tp, w, h = _open_camera_display(sensor_id, display_mode)
        debounce_ms = 300
        last_ms = [0]
        latched_ref = [False]
        fps = time.clock()

        while True:
            fps.tick()
            action = _menu_one_frame(sensor, tp, w, h, debounce_ms, last_ms, latched_ref)
            if not action:
                continue
            if action == "exit":
                break

            if action == "capture":
                try:
                    import app_capture
                    app_capture.run_shared(sensor, tp, w, h)
                except:
                    pass
                last_ms[0] = 0
                latched_ref[0] = False

            elif action == "register":
                run_feature_face_register_root(sensor, w, h)
                nn.shrink_memory_pool()
                gc.collect()
                last_ms[0] = 0
                latched_ref[0] = False

            elif action == "recognize":
                run_feature_face_recognition_shared(sensor, tp, w, h)
                nn.shrink_memory_pool()
                gc.collect()
                last_ms[0] = 0
                latched_ref[0] = False

    finally:
        if sensor:
            _close_camera_display(sensor)

if __name__ == "__main__":
    main()
