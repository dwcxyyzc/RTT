import os
import gc
import sys
import time
import ulab.numpy as np
import image


def _prepend_paths_for_register():
    """保证本目录、上级目录、常见 SD 路径在 sys.path，便于 face_register_core / libs。"""
    try:
        here = os.path.dirname(__file__)
    except Exception:
        here = ""
    candidates = []
    if here:
        candidates.append(here)
        s = here.rstrip("/")
        if "/" in s:
            par = s.rsplit("/", 1)[0]
            if par and par != s:
                candidates.append(par)
    for extra in (
        "/sdcard/app",
        "/sdcard/examples",
        "/sdcard",
    ):
        if extra not in candidates:
            candidates.append(extra)
    seen = set(sys.path)
    for p in candidates:
        if not p or p in seen:
            continue
        try:
            os.listdir(p)
        except Exception:
            continue
        sys.path.insert(0, p)
        seen.add(p)


def _import_face_registration():
    _prepend_paths_for_register()
    try:
        from face_register_core import FaceRegistration

        print("[REG] 使用 face_register_core.FaceRegistration（ASCII 模块）")
        return FaceRegistration
    except ImportError as e1:
        try:
            from 人脸注册 import FaceRegistration

            print("[REG] 使用 人脸注册.FaceRegistration")
            return FaceRegistration
        except ImportError as e2:
            print("[ERR] 无法导入人脸注册逻辑。已尝试: face_register_core, 人脸注册")
            print("[ERR] face_register_core:", e1)
            print("[ERR] 人脸注册:", e2)
            print("[ERR] sys.path:", sys.path)
            raise ImportError("no FaceRegistration (see face_register_core.py next to app_register_offline)") from e2


def run(
    database_img_dir="/sdcard/examples/utils/db_img/",
    database_dir="/sdcard/examples/utils/db/",
    face_det_kmodel_path="/sdcard/examples/kmodel/face_detection_320.kmodel",
    face_reg_kmodel_path="/sdcard/examples/kmodel/face_recognition.kmodel",
    anchors_path="/sdcard/examples/utils/prior_data_320.bin",
    confidence_threshold=0.5,
    nms_threshold=0.2,
):
    import nncase_runtime as nn

    FaceRegistration = _import_face_registration()

    fr = None
    ok_files = 0
    err_files = 0

    try:
        try:
            anchors = np.fromfile(anchors_path, dtype=np.float).reshape((4200, 4))
        except Exception as e:
            print("[REG] 读取 anchors 失败:", anchors_path, e)
            try:
                sys.print_exception(e)
            except Exception:
                pass
            return

        try:
            fr = FaceRegistration(
                face_det_kmodel_path,
                face_reg_kmodel_path,
                det_input_size=[320, 320],
                reg_input_size=[112, 112],
                database_dir=database_dir,
                anchors=anchors,
                confidence_threshold=confidence_threshold,
                nms_threshold=nms_threshold,
            )
        except Exception as e:
            print("[REG] FaceRegistration 初始化失败:", e)
            try:
                sys.print_exception(e)
            except Exception:
                pass
            return

        try:
            img_list = os.listdir(database_img_dir)
        except OSError as e:
            print("[REG] 无法列出目录:", database_img_dir, e)
            return

        image_files = [
            f
            for f in img_list
            if f.endswith(".jpg")
            or f.endswith(".png")
            or f.endswith(".jpeg")
            or f.endswith(".bmp")
        ]
        if not image_files:
            print("[REG] 目录中无 jpg/png/jpeg/bmp，本次离线注册跳过（不视为错误）")
        else:
            print("[REG] 待处理图片数:", len(image_files))

        for idx, img_file in enumerate(image_files):
            full_img_file = database_img_dir + img_file
            try:
                try:
                    img = image.Image(full_img_file)
                except Exception as e:
                    print("[REG] 无法打开图片，跳过:", full_img_file, e)
                    err_files += 1
                    continue

                try:
                    img.compress_for_ide()
                except Exception:
                    pass

                try:
                    rgb888p_img_ndarry = fr.image2rgb888array(img)
                except Exception as e:
                    print("[REG] 转 RGB 失败，跳过:", img_file, e)
                    err_files += 1
                    try:
                        del img
                    except Exception:
                        pass
                    continue

                try:
                    fr.run(rgb888p_img_ndarry, img_file)
                    ok_files += 1
                except Exception as e:
                    print("[REG] 检测/注册过程异常，跳过:", img_file, e)
                    err_files += 1
                    try:
                        sys.print_exception(e)
                    except Exception:
                        pass
                finally:
                    try:
                        del rgb888p_img_ndarry
                    except Exception:
                        pass
                    try:
                        del img
                    except Exception:
                        pass

            except Exception as e:
                print("[REG] 单张处理外层异常，跳过:", img_file, e)
                err_files += 1
                try:
                    sys.print_exception(e)
                except Exception:
                    pass

            if (idx % 8) == 0:
                try:
                    gc.collect()
                except Exception:
                    pass
            if (idx % 24) == 0:
                try:
                    nn.shrink_memory_pool()
                except Exception:
                    pass

        print("[REG] 离线注册结束：检测流程未抛错=", ok_files, "张；打开/转换/推理异常跳过=", err_files)

    except Exception as e:
        print("[REG] 未预期的总异常（已尽量局部化处理单张）:", e)
        try:
            sys.print_exception(e)
        except Exception:
            pass
    finally:
        if fr is not None:
            try:
                fr.face_det.deinit()
            except Exception:
                pass
            try:
                fr.face_reg.deinit()
            except Exception:
                pass
        for _ in range(3):
            try:
                nn.shrink_memory_pool()
            except Exception:
                pass
            try:
                gc.collect()
            except Exception:
                pass
            try:
                time.sleep_ms(80)
            except Exception:
                time.sleep(0.08)


if __name__ == "__main__":
    run()
