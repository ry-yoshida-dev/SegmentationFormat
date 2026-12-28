# dataset_classes

## Overview

The classes of public segmentation datasets that have things and stuff, as enums deriving from `PanopticClass`. It extends `DatasetClass` of [ObjectDetectionFormat](https://github.com/ry-yoshida-dev/ObjectDetectionFormat), which has the classes of datasets with objects only, such as `Coco80Class`.

## Components

| Component | Description |
| --------- | ----------- |
| [base.py](./base.py) | `PanopticClass`: base of every enum, which tells things from stuff. |
| [datasets/](./datasets/README.md) | The classes of each dataset, numbered as models output them. |
| [category_ids/](./category_ids/README.md) | The numbers annotation files give the classes, where models use others. |

## Examples

```python
is_person = class_indices == CocoPanopticClass.PERSON
CocoPanopticClass.PERSON.is_thing  # True
CocoPanopticClass.RUG_MERGED.category_id  # 200
Ade20kClass.find("Traffic Light")  # Ade20kClass.TRAFFIC_LIGHT
```
