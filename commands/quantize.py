from os.path import join
import numpy as np
import cv2
from typing import Dict, List

from mera_models.utils import quantize_with_mera_wrapper

from commands.utils import LetterBox   # for pre-processing and post-processing

def get_args():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--coco_dir",
        default="/netshare/data/datasets/coco",
        type=str,
    )
    parser.add_argument(
        "--model_path",
        #default="./source_model_files/yolo11m.onnx",
        type=str,
    )
    parser.add_argument(
        "--qtzed_path",
        default="./source_model_quantized/model_qtz.mera",
        type=str,
    )
    parser.add_argument(
        "--input_height",
        default=640,
        type=int,
        help="input height, default is 640",
    )
    parser.add_argument(
        "--input_width",
        default=640,
        type=int,
        help="input width, default is 640",
    )
    parser.add_argument(
        "--calib_imgs_num",
        default=5,
        type=int,
    )
    parser.add_argument(
        "--eval_imgs_num",
        default=1,
        type=int,
    )
    parser.add_argument(
        "--device",
        default="sakura2",
        type=str,
    )
    parser.add_argument(
        "--letterbox",
        action='store_true',
    )
    return parser.parse_args()    

def make_random_input(size_dt):
    if isinstance(size_dt, Dict):
        input_lst = [v for k, v in size_dt.items()]
    else:
        input_lst = size_dt

    assert isinstance(input_lst, List), "input_lst must be a List"

    data = []
    for v in input_lst:
        if isinstance(v[0], int):
            data.append(np.random.rand(*v).astype(np.float32))
        else:
            data.append(np.random.rand(*v[0]).astype(v[1]))

    return data if len(data) > 1 else data[0]

def preprocess_input(im, imgsz=[640, 640], channel_order="NCHW", letterbox=False):
    if letterbox:
        letterbox = LetterBox(
            imgsz,
            auto=False,
            stride=32,
        )
        im = np.stack([letterbox(image=im)]).astype(np.float32)
    if im.shape[-1] == 3:
        im = im[..., ::-1]  # BGR to RGB
    if channel_order == "NCHW":
        im = im.transpose((0, 3, 1, 2))  # BHWC to BCHW, (n, 3, h, w)
    im = np.ascontiguousarray(im)  # contiguous
    im /= 255.0  # 0 - 255 to 0.0 - 1.0
    return im

def get_calib_inputs(size, image_num, coco_dir, letterbox=False):
    coco_val_txt = join(coco_dir, "mlperf_calibration_coco_cal_images_list.txt")
    with open(coco_val_txt, "r") as f:
        path_lst = f.readlines()
    # cleanup and add base dir
    path_lst = [join(coco_dir, p[2:].strip()) for p in path_lst]

    print(f"using {image_num} images")

    # probably image_num not more than 5k
    arr_lst = []
    for image_path in path_lst[:image_num]:
        # image_path = "./data/horses.jpg"
        image = cv2.imread(image_path)
        arr = preprocess_input(image, size, letterbox=letterbox)
        arr_lst.append(arr)

    return arr_lst

def quantize(
    source_fp32_path,
    qtzed_path,
    calib_imgs_num,
    eval_imgs_num,
    coco_dir,
    size,
    platform,
    letterbox,
):
    print("init models")
    # input_shape = [1, 3, size, size]
    calibration_imgs = get_calib_inputs(size, calib_imgs_num, coco_dir, letterbox)
    eval_imgs = get_calib_inputs(size, eval_imgs_num, coco_dir, letterbox)
    calib_data = [{"images": v} for v in calibration_imgs]
    eval_data = [{"images": v} for v in eval_imgs]

    print(f"Running MERA quantization ...")
    qtzed_path, qlty = quantize_with_mera_wrapper(
        source_fp32_path=source_fp32_path,
        shape_mapping={},
        platform=platform,
        qtzed_path=qtzed_path,
        calib_data=calib_data,
        eval_data=eval_data,
        qtz_quality_check=True,
    )

    return qtzed_path

def main():
    args = get_args()
    size = (args.input_width, args.input_height)
    qtzed_path = quantize(
        args.model_path,
        args.qtzed_path,
        args.calib_imgs_num,
        args.eval_imgs_num,
        args.coco_dir,
        size,
        args.device,
        args.letterbox,
    )
    print(f"QUANTIZATION SUCCESS, saved at {qtzed_path}")

if __name__ == "__main__":
    main()
