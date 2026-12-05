"""
Tool to load a single model and predict on given file(s).
"""

from __future__ import annotations
import sys
import os
from pathlib import Path
import warnings
import logging

import click
import numpy as np
from numpy._typing import NDArray
import cv2

from ..reorder import Reorder # for reading_order
from ..eynollah import Eynollah
from ..model_zoo import EynollahModelZoo
from ..utils import is_xml_filename, is_image_filename
from ..utils.resize import resize_image
from ..utils.tiling import do_prediction
from ..utils.utils_ocr import (
    decode_batch_predictions,
    preprocess_and_resize_image_for_ocrcnn_model,
)


with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    
class SBBPredict(Eynollah):
    def __init__(
            self,
            *,
            model_dir: str,
            task: str,
            device: str = '',
            patches : bool = False,
            min_area : float = 0.,
            class_names : list[str] = [], # ruff: ignore[B006] (safe here)
    ):
        self.logger = logging.getLogger('eynollah.predict')
        self.class_names = class_names
        self.min_area = float(min_area)
        self.patches = patches
        self.task = task
        # dummy zoo without multi-model / specs / VRAM limit / predictor mechanisms
        # (i.e. just re-use its device config and model loading facilities)
        self.model_zoo = EynollahModelZoo(basedir=".")
        if self.task == 'transformer-ocr':
            self.model = self.model_zoo._load_trocr_model(model_dir, device=device)
        else:
            self.model = self.model_zoo._load_keras_model(self.task, model_dir, device=device)
            if self.task == 'cnn-rnn-ocr':
                from .models import cnn_rnn_ocr_model4inference
                self.model, self.num2char = cnn_rnn_ocr_model4inference(
                    self.model, Path(model_dir), bare=True)
            _, self.input_height, self.input_width, _ = self.model.input_shape
            self.n_classes = self.model.output_shape[-1]
        if not hasattr(self.model, 'predict'):
            # not necessary with Predictor pattern:
            self.model.predict = self.model.predict_on_batch
        self.model_zoo._loaded[self.task] = self.model # for reading_order

    def run_single(self,
                   filename: str,
                   img_pil=None,
    ):
        image = self.cache_images(image_filename=filename, image_pil=img_pil)
        img = self.imread(image)
        if self.task == 'classification':
            if img.ndim == 2:
                img = img[:, :, np.newaxis]
            if img.shape[2] == 1:
                img = np.repeat(img, 3, axis=2)
            img = img / 255.0
            img = resize_image(img, self.input_height, self.input_width)
            pred = self.model.predict(img[np.newaxis], verbose=0)[0]
            best = np.argmax(pred)
            return pred

        elif self.task == "cnn-rnn-ocr":
            img = preprocess_and_resize_image_for_ocrcnn_model(
                img, self.input_height, self.input_width)
            preds = self.model.predict(img[np.newaxis], verbose=0)
            pred_texts = decode_batch_predictions(preds, self.num2char)
            pred_texts = pred_texts[0].replace("[UNK]", "")
            return pred_texts

        elif self.task == "transformer-ocr":
            # convert BGR → RGB
            img = img[:, :, ::-1]
            text, conf = self.model.predict(img)
            return text

        else:
            pred = do_prediction(img, self.model,
                                 logger=self.logger,
                                 patches=self.patches,
                                 is_enhancement=self.task == "enhancement")
            over, only = visualize_model_output(pred, img, self.task)
            return pred, over, only

    def run(self,
            filename_in: str | None = None,
            dir_in: str | None = None,
            dir_in_gt: str | None = None,
            dir_out: str | None = None,
            dir_out_lt: str | None = None,
    ):
        if self.task == 'reading_order':
            fun_filename = is_xml_filename
        else:
            fun_filename = is_image_filename
        if dir_in:
            filenames = [os.path.join(dir_in, filename)
                         for filename in filter(fun_filename, os.listdir(dir_in))]
        elif filename_in:
            filenames = [filename_in]
        else:
            raise ValueError("run requires either a single filename or a directory")

        if dir_in_gt:
            ious, f1s = [], []
        for filename in filenames:
            if self.task == 'reading_order':
                # re-use functions from Reorder.run_single():
                # - Reorder.read_xml()
                # - Eynollah.run_order_of_regions_with_model()
                # - writing back PAGE result
                reorder = Reorder(model_zoo=self.model_zoo,
                                  logger=self.logger,
                                  model_based=True,
                                  min_area=self.min_area)
                reorder.run_single(filename, dir_out=dir_out, overwrite=True)
                continue

            res = self.run_single(filename)
            if len(filenames) > 1:
                prefix = filename + ":\t"
            else:
                prefix = ""
            filename = Path(filename)
            if self.task == 'classification':
                best = np.argmax(res)
                if len(self.class_names):
                    name = self.class_names[best]
                else:
                    name = str(best)
                print(prefix +
                      f"class probs: {np.around(res, decimals=5)}"
                      f" best class: {name}")
                if dir_out:
                    dir_out_best = Path(dir_out) / name
                    dir_out_best.mkdir(parents=True, exist_ok=True)
                    if not (destination := (dir_out_best / filename.name)).exists():
                        destination.symlink_to(filename.resolve())

            elif self.task in ("cnn-rnn-ocr", "transformer-ocr"):
                print(prefix + f"detected text: {res}")
                if dir_out:
                    with open(os.path.join(dir_out, filename.stem + ".pred.txt"),
                              "w") as f:
                        f.writelines(res)
            else:
                pred, overlayed, only_layout = res
                if self.task == 'enhancement':
                    if dir_out:
                        cv2.imwrite(os.path.join(dir_out, filename.stem + ".png"), pred)
                    continue
                if dir_out:
                    cv2.imwrite(os.path.join(dir_out, filename.stem + ".png"), overlayed)
                if dir_out_lt and only_layout is not None:
                    cv2.imwrite(os.path.join(dir_out_lt, filename.stem + ".png"), only_layout)
                if dir_in_gt:
                    gt_img = cv2.imread(os.path.join(dir_in_gt, filename.stem + ".png"))
                    if gt_img.ndim == 3:
                        # old inference and gt_gen_utils behaviour: RGB only using R channel
                        gt_img = gt_img[:, :, 0]
                    print(prefix)
                    for lis, res in zip((ious, f1s), IoU(self.n_classes, self.class_names,
                                                         gt_img, pred)):
                        lis.extend(res)
        if dir_in_gt and len(filenames) > 1:
            print_means(self.n_classes, ious, f1s)

def visualize_model_output(prediction, img, task) -> tuple[NDArray, NDArray]:
    if task == "binarization":
        prediction = prediction * -1 + 1 # invert
        added_image = prediction * 255
        layout_only = None
    elif task == "enhancement":
        added_image = None
        layout_only = None
    else:
        rgb_colors = {
            '0' : [255, 255, 255],
            '1' : [255, 0, 0],
            '2' : [255, 125, 0],
            '3' : [255, 0, 125],
            '4' : [125, 125, 125],
            '5' : [125, 125, 0],
            '6' : [0, 125, 255],
            '7' : [0, 125, 0],
            '8' : [125, 125, 125],
            '9' : [0, 125, 255],
            '10' : [125, 0, 125],
            '11' : [0, 255, 0],
            '12' : [0, 0, 255],
            '13' : [0, 255, 255],
            '14' : [255, 125, 125],
            '15' : [255, 0, 255],
        }
        layout_only = np.zeros(img.shape, dtype=np.uint8)
        for label in np.unique(prediction):
            rgb_label = rgb_colors[str(label)]
            where = prediction == label
            layout_only[where] = rgb_label

        img = resize_image(img, layout_only.shape[0], layout_only.shape[1])
        added_image = cv2.addWeighted(img, 0.5, layout_only, 0.1, 0)

    return added_image, layout_only

def IoU(n_classes, class_names, y_gt, y_pred):
    ## mean Intersection over Union
    ## Mean IoU = TP/(FN + TP + FP)

    IoUs = []
    F1s = []
    Nclass = np.unique(y_gt)
    for c in Nclass:
        TP = np.count_nonzero((y_gt == c) & (y_pred == c))
        FP = np.count_nonzero((y_gt != c) & (y_pred == c))
        FN = np.count_nonzero((y_gt == c) & (y_pred != c))
        IoU = TP / float(TP + FP + FN or np.nan)
        F1 = 2 * TP / float(2 * TP + FP + FN or np.nan) # i.e. Dice
        Pr = TP / float(TP + FP or np.nan)
        Rc = TP / float(TP + FN or np.nan)
        if n_classes > 2:
            if len(class_names):
                name = class_names[c]
            else:
                name = f"class {c:02.0f}"
            print(f"{name:6s}: #TP={TP:7.0f} #FP={FP:7.0f} "
                  f"#FN={FN:6.0f} IoU={IoU:.2f} F1={F1:.2f} "
                  f"Pr={Pr:.2f} Rc={Rc:.2f}")
        IoUs.append(IoU)
        F1s.append(F1)
    print_means(n_classes, IoUs, F1s)
    return IoUs, F1s

def print_means(n_classes, IoUs, F1s):
    if n_classes > 2:
        mIoU = np.mean(IoUs)
        mF1 = np.mean(F1s)
        print("_________________")
        print(f"Mean IoU={mIoU:.3f} F1={mF1}")
    else:
        # 2 classes: skip bg
        mIoU = IoUs[1]
        mF1 = F1s[1]
        print("_________________")
        print(f"IoU={mIoU:4.3f} F1={mF1}")

@click.command()
@click.option(
    "--device",
    "-D",
    help="placement of computations for the model; if none (default), will try to use the first available GPU or fall back to CPU; set string to force using a device (e.g. 'GPU0' or 'CPU')",
)
@click.option(
    "--model",
    "-m",
    help="directory of model",
    type=click.Path(exists=True, file_okay=False),
    required=True,
)
@click.option(
    "--task",
    "-t",
    help="type of model",
    type=click.Choice(['classification',
                       'binarization',
                       'enhancement',
                       'segmentation',
                       'reading_order',
                       'cnn-rnn-ocr',
                       'transformer-ocr']),
    required=True,
)
@click.option(
    "--image", "--input", 
    "-i",
    help="single input filename (typically an image, but a PAGE-XML for reading_order task)",
    type=click.Path(exists=True, dir_okay=False),
)
@click.option(
    "--dir_in",
    "-di",
    help="directory of input files",
    type=click.Path(exists=True, file_okay=False),
)
@click.option(
    "--save",
    "-s",
    help="directory for output files (typically an image, but a PAGE-XML for reading_order task)",
    type=click.Path(exists=True, file_okay=False),
)
@click.option(
    "--save_layout",
    "-sl",
    help="directory for extra output files (as an image of the layout only; only for segmentation tasks)",
    type=click.Path(exists=True, file_okay=False),
)
@click.option(
    "--ground_truth",
    "-gt",
    help="directory of ground truth files (as an image of the layout only) to compare with the prediction (IoU)",
    type=click.Path(exists=True, file_okay=False),
)
@click.option(
    "--patches",
    "-p",
    is_flag=True,
    help="run inference with tiling (i.e. looping in patches over input image; only for segmentation tasks)",
)
@click.option(
    "--min_area",
    "-min",
    help="minimum area of regions (relative to page) considered for reading order detection; zero (default) means all",
    type=click.FloatRange(min=0., max=1.),
    default=0.,
)
@click.option(
    "--class_names",
    "-C",
    help="pass these as comma-separated argument (in numeric order of the classes) to be shown instead of integer results",
)
def main(image, dir_in, device, model, task, patches, save, save_layout, ground_truth, min_area, class_names):
    assert image or dir_in, "Either a single input file -i or an input directory -di is required"
    inf = SBBPredict(model_dir=model,
                     task=task,
                     device=device,
                     patches=patches,
                     min_area=min_area,
                     class_names=(class_names or "").split(','))
    inf.run(filename_in=image,
            dir_in=dir_in,
            dir_in_gt=ground_truth,
            dir_out=save,
            dir_out_lt=save_layout,
    )
