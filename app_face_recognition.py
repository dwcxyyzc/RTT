import gc, sys
import nncase_runtime as nn

from libs.PipeLine import PipeLine, ScopedTiming
from 人脸识别 import FaceRecognition
import ulab.numpy as np


def run(
    display_mode="lcd",
    rgb888p_size=(1920, 1080),
    display_size=(800, 480),
    face_det_kmodel_path="/sdcard/examples/kmodel/face_detection_320.kmodel",
    face_reg_kmodel_path="/sdcard/examples/kmodel/face_recognition.kmodel",
    anchors_path="/sdcard/examples/utils/prior_data_320.bin",
    database_dir="/sdcard/examples/utils/db/",
    confidence_threshold=0.5,
    nms_threshold=0.2,
    face_recognition_threshold=0.75,
):
    anchors = np.fromfile(anchors_path, dtype=np.float).reshape((4200, 4))

    pl = PipeLine(rgb888p_size=list(rgb888p_size), display_size=list(display_size), display_mode=display_mode)
    pl.create()

    fr = FaceRecognition(
        face_det_kmodel_path,
        face_reg_kmodel_path,
        det_input_size=[320, 320],
        reg_input_size=[112, 112],
        database_dir=database_dir,
        anchors=anchors,
        confidence_threshold=confidence_threshold,
        nms_threshold=nms_threshold,
        face_recognition_threshold=face_recognition_threshold,
        rgb888p_size=list(rgb888p_size),
        display_size=list(display_size),
    )

    try:
        frame_i = 0
        while True:
            # 允许外部退出点
            try:
                import os
                os.exitpoint()
            except Exception:
                pass

            with ScopedTiming("total", 0):
                img = pl.get_frame()
                det_boxes, recg_res = fr.run(img)
                fr.draw_result(pl, det_boxes, recg_res)
                pl.show_image()

            frame_i += 1
            if (frame_i % 12) == 0:
                gc.collect()
            if (frame_i % 60) == 0:
                try:
                    nn.shrink_memory_pool()
                except Exception:
                    pass
    except KeyboardInterrupt:
        pass
    except Exception as e:
        sys.print_exception(e)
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
            pl.destroy()
        except Exception:
            pass
        gc.collect()


if __name__ == "__main__":
    run()

