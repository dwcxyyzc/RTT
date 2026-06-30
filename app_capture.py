import time, os, sys
import gc

from media.sensor import Sensor, CAM_CHN_ID_0
from media.display import Display
from media.media import MediaManager

from machine import TOUCH


def _ensure_dir(path):
    try:
        os.stat(path)
    except OSError:
        os.mkdir(path)


def _sanitize_name(s):
    out = []
    for ch in s:
        o = ord(ch)
        ok = (48 <= o <= 57) or (65 <= o <= 90) or (97 <= o <= 122) or ch in ("_", "-", ".")
        if ok:
            out.append(ch)
    return "".join(out)[:32]


def _save_jpg_by_compress(img_obj, filename, quality=95):
    compressed_data = img_obj.compress(quality=quality)
    with open(filename, "wb") as f:
        f.write(compressed_data)
    try:
        os.sync()
    except Exception:
        pass


def run_shared(
    sensor,
    tp,
    display_w,
    display_h,
    save_dir="/sdcard/examples/utils/db_img",
    quality=95,
    corner_status="当前：照片采集",
):
    """
    在「已 init 且 sensor.run() 的同一套 Sensor/Display/MediaManager」上跑拍照界面。
    不再调用 Display.init / MediaManager.init，避免与菜单切换时 VB 池 pool_id 错乱。
    corner_status：右下角当前功能提示；传空字符串可关闭。
    """
    print("[功能一] run_shared：共用当前摄像头/显示管线，save_dir:", save_dir)
    _ensure_dir(save_dir)

    debounce_ms = 300
    last_press_ms = 0
    touch_latched = False

    UI_PREVIEW = 0
    UI_NAMING = 1
    ui_state = UI_PREVIEW

    pending_img = None
    input_name = ""
    status_text = ""
    status_ts = 0

    btn_h = 60
    btn_w = 200
    btn_gap = 12
    btn_y = 10
    btn_capture = (10, btn_y, btn_w, btn_h)
    btn_quit = (10 + btn_w + btn_gap, btn_y, btn_w, btn_h)

    kb_top = 90
    kb_key_w = 72
    kb_key_h = 52
    kb_gap = 8

    kb_rows = [
        list("1234567890"),
        list("QWERTYUIOP"),
        list("ASDFGHJKL"),
        ["Z", "X", "C", "V", "B", "N", "M"],
    ]

    def in_rect(x, y, rect):
        rx, ry, rw, rh = rect
        return (rx <= x <= rx + rw) and (ry <= y <= ry + rh)

    def set_status(t):
        nonlocal status_text, status_ts
        status_text = t
        status_ts = time.ticks_ms()
        print("[CAPTURE]", t)

    def draw_button(img_, rect, text, bg, fg):
        img_.draw_rectangle(rect[0], rect[1], rect[2], rect[3], color=bg, thickness=2, fill=True)
        img_.draw_string_advanced(rect[0] + 14, rect[1] + 14, 26, text, color=fg)

    def build_keys():
        keys = []
        y = kb_top
        for row in kb_rows:
            x = 10
            for k in row:
                rect = (x, y, kb_key_w, kb_key_h)
                keys.append((rect, k))
                x += kb_key_w + kb_gap
            y += kb_key_h + kb_gap
        y += 6
        keys.append(((10, y, 140, 56), "SPACE"))
        keys.append(((10 + 140 + 10, y, 140, 56), "BACK"))
        keys.append(((10 + 2 * (140 + 10), y, 140, 56), "CLEAR"))
        keys.append(((display_w - 170, y, 160, 56), "OK"))
        keys.append(((display_w - 170, y - 66, 160, 56), "CANCEL"))
        return keys

    kb_keys = build_keys()
    fps = time.clock()

    while True:
        fps.tick()
        os.exitpoint()

        img = sensor.snapshot(chn=CAM_CHN_ID_0)
        now = time.ticks_ms()

        if tp is not None:
            p = tp.read(1)
            if p == ():
                touch_latched = False
            else:
                if (not touch_latched) and (time.ticks_diff(now, last_press_ms) > debounce_ms):
                    touch_latched = True
                    point = p[0]
                    tx = int(point.x)
                    ty = int(point.y)

                    if ui_state == UI_PREVIEW:
                        if in_rect(tx, ty, btn_quit):
                            print("[功能一] 用户返回菜单")
                            return
                        if in_rect(tx, ty, btn_capture):
                            try:
                                pending_img = img.copy()
                            except Exception:
                                pending_img = img
                            input_name = ""
                            ui_state = UI_NAMING
                            set_status("请输入文件名，然后点确定")
                            last_press_ms = now

                    else:
                        hit = None
                        for rect, key in kb_keys:
                            if in_rect(tx, ty, rect):
                                hit = key
                                break
                        if hit:
                            if hit == "SPACE":
                                input_name = _sanitize_name(input_name + "_")
                            elif hit == "BACK":
                                input_name = input_name[:-1]
                            elif hit == "CLEAR":
                                input_name = ""
                            elif hit == "CANCEL":
                                pending_img = None
                                input_name = ""
                                ui_state = UI_PREVIEW
                                set_status("已取消")
                            elif hit == "OK":
                                name = _sanitize_name(input_name)
                                if not name:
                                    set_status("文件名不能为空")
                                else:
                                    filename = "{}/{}.jpg".format(save_dir, name)
                                    ok_img = pending_img if pending_img is not None else img
                                    _save_jpg_by_compress(ok_img, filename, quality=quality)
                                    pending_img = None
                                    input_name = ""
                                    ui_state = UI_PREVIEW
                                    set_status("保存完成")
                            else:
                                input_name = _sanitize_name(input_name + hit)
                            last_press_ms = now

        if ui_state == UI_PREVIEW:
            img.draw_rectangle(btn_capture[0], btn_capture[1], btn_capture[2], btn_capture[3], color=(0, 255, 0), thickness=2, fill=True)
            img.draw_string_advanced(btn_capture[0] + 20, btn_capture[1] + 16, 28, "拍照", color=(0, 0, 0))

            img.draw_rectangle(btn_quit[0], btn_quit[1], btn_quit[2], btn_quit[3], color=(255, 0, 0), thickness=2, fill=True)
            img.draw_string_advanced(btn_quit[0] + 20, btn_quit[1] + 16, 28, "返回", color=(255, 255, 255))
        else:
            img.draw_rectangle(10, 10, display_w - 20, 70, color=(0, 0, 0), thickness=2, fill=True)
            img.draw_string_advanced(18, 18, 26, "文件名: " + input_name, color=(255, 255, 0))
            for rect, key in kb_keys:
                if key == "OK":
                    bg, fg, label = (0, 200, 0), (0, 0, 0), "确定"
                elif key == "CANCEL":
                    bg, fg, label = (200, 0, 0), (255, 255, 255), "取消"
                elif key == "SPACE":
                    bg, fg, label = (40, 40, 40), (255, 255, 255), "空格"
                elif key == "BACK":
                    bg, fg, label = (40, 40, 40), (255, 255, 255), "退格"
                elif key == "CLEAR":
                    bg, fg, label = (40, 40, 40), (255, 255, 255), "清空"
                else:
                    bg, fg, label = (40, 40, 40), (255, 255, 255), key
                draw_button(img, rect, label, bg, fg)

        img.draw_string_advanced(0, 0, 24, "FPS: {}".format(fps.fps()), color=(255, 0, 0))
        if status_text and (time.ticks_diff(time.ticks_ms(), status_ts) < 2000):
            img.draw_string_advanced(0, display_h - 56, 24, status_text, color=(255, 255, 0))
        if corner_status:
            img.draw_string_advanced(
                max(8, display_w - 300), display_h - 26, 20, corner_status, color=(200, 255, 255)
            )

        Display.show_image(img)


def run(
    sensor_id=2,
    display_mode="LCD",
    save_dir="/sdcard/examples/utils/db_img",
    quality=95,
):
    """独立运行拍照（自己 init/deinit 整套路由），给单独执行脚本用。"""
    if display_mode == "VIRT":
        display_w, display_h, fps_n = 1920, 1080, 30
    elif display_mode == "LCD":
        display_w, display_h, fps_n = 800, 480, 60
    elif display_mode == "HDMI":
        display_w, display_h, fps_n = 1920, 1080, 30
    else:
        raise ValueError("未知的 display_mode")

    print("[功能一] run() 独立模式，save_dir:", save_dir)
    sensor = None
    tp = None
    try:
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
        sensor.set_framesize(width=display_w, height=display_h, chn=CAM_CHN_ID_0)
        sensor.set_pixformat(Sensor.RGB565, chn=CAM_CHN_ID_0)

        if display_mode == "VIRT":
            Display.init(Display.VIRT, width=display_w, height=display_h, fps=fps_n)
        elif display_mode == "LCD":
            Display.init(Display.ST7701, width=display_w, height=display_h, to_ide=True)
        else:
            Display.init(Display.LT9611, width=display_w, height=display_h, to_ide=True)

        MediaManager.init()
        sensor.run()
        print("[功能一] Sensor/Display/Media 初始化完成")

        try:
            tp = TOUCH(0)
        except Exception as e:
            tp = None
            sys.print_exception(e)

        run_shared(sensor, tp, display_w, display_h, save_dir=save_dir, quality=quality)

    finally:
        try:
            if sensor is not None:
                sensor.stop()
        except Exception:
            pass
        try:
            os.exitpoint(os.EXITPOINT_ENABLE_SLEEP)
            time.sleep_ms(100)
        except Exception:
            pass
        try:
            MediaManager.deinit()
        except Exception:
            pass
        try:
            Display.deinit()
        except Exception:
            pass
        try:
            gc.collect()
        except Exception:
            pass
        try:
            time.sleep_ms(200)
        except Exception:
            time.sleep(0.2)


if __name__ == "__main__":
    run()
