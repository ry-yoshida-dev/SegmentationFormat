import subprocess
import sys

import numpy as np
import pytest
from object_detection_format import Coco80Class

from segmentation_format import (
    Ade20kClass,
    CityscapesCategoryId,
    CityscapesClass,
    CocoPanopticCategoryId,
    CocoPanopticClass,
    PanopticClass,
)


@pytest.mark.parametrize(
    ("dataset", "class_count", "thing_count"),
    [(CocoPanopticClass, 133, 80), (Ade20kClass, 150, 100), (CityscapesClass, 19, 8)],
)
def test_classes_are_numbered_without_gaps(dataset: type[PanopticClass], class_count: int, thing_count: int) -> None:
    assert [member.value for member in dataset] == list(range(class_count))
    assert sum(member.is_thing for member in dataset) == thing_count
    assert len(set(dataset.category_ids().tolist())) == class_count


def test_category_ids_are_those_of_the_annotation_files() -> None:
    assert [member.name for member in CocoPanopticCategoryId] == [member.name for member in CocoPanopticClass]
    assert [member.name for member in CityscapesCategoryId] == [member.name for member in CityscapesClass]
    assert (CocoPanopticClass.PERSON.category_id, CocoPanopticClass.RUG_MERGED.category_id) == (1, 200)
    assert (CityscapesClass.ROAD.category_id, CityscapesClass.BICYCLE.category_id) == (7, 33)
    assert (Ade20kClass.WALL.category_id, Ade20kClass.FLAG.category_id) == (1, 150)


def test_the_things_of_coco_are_the_object_classes() -> None:
    things: list[CocoPanopticClass] = [member for member in CocoPanopticClass if member.is_thing]
    assert [(member.name, member.value) for member in things] == [(member.name, member.value) for member in Coco80Class]
    np.testing.assert_array_equal(CocoPanopticClass.category_ids()[:80], Coco80Class.category_ids())


def test_importing_the_classes_does_not_load_opencv() -> None:
    script: str = "import sys, segmentation_format; print('cv2' in sys.modules)"
    completed: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert completed.stdout.strip() == "False"
