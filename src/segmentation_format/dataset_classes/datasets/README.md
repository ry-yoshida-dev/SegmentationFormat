# datasets

## Overview

One enum per public dataset, numbered from 0 without gaps, as models output its classes.

## Components

| Component | Description |
| --------- | ----------- |
| [coco_panoptic.py](./coco_panoptic.py) | `CocoPanopticClass`: 80 things and 53 stuff classes. |
| [ade20k.py](./ade20k.py) | `Ade20kClass`: 100 things and 50 stuff classes; its files use the number plus 1. |
| [cityscapes.py](./cityscapes.py) | `CityscapesClass`: 8 things and 11 stuff classes. |
