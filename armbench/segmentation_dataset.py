"""Detectron2 dataset dictionaries for the ARMBench segmentation annotations."""
import os

import cv2
import numpy as np
from detectron2.data import DatasetCatalog
from detectron2.structures import BoxMode


def ArmbenchSegDataset(data_path, split):
    items = np.load(os.path.join(data_path, f"{split}_annotation.npy"), allow_pickle=True)
    dataset_dicts = []
    for index, item in enumerate(items):
        annotations = list(item.values())
        filename = os.path.join(data_path, "images", annotations[0]["image"])
        image = cv2.imread(filename)
        if image is None:
            raise FileNotFoundError(filename)
        height, width = image.shape[:2]

        objects = []
        for annotation in annotations:
            shape = annotation["annotations"]
            polygon = [coordinate + 0.5 for point in shape["points"] for coordinate in point]
            objects.append({
                "bbox": shape["bbox"] if "bbox" in shape else annotation["bbox"],
                "bbox_mode": BoxMode.XYXY_ABS,
                "segmentation": [polygon],
                "category_id": 0,
            })
        dataset_dicts.append({
            "file_name": filename,
            "image_id": index,
            "height": height,
            "width": width,
            "annotations": objects,
        })
    return dataset_dicts


def register_armbench_segmentation(data_path):
    for split in ("train", "val", "test"):
        DatasetCatalog.register(f"ArmbenchSegDataset_{split}",
                                lambda split=split: ArmbenchSegDataset(data_path, split))


register_armbench_segmentation("../dataset/armbench/armbench-segmentation-0.1/mix-object-tote")
