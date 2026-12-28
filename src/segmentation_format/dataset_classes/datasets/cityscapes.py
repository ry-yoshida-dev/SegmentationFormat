from typing import override

from ..base import PanopticClass
from ..category_ids import CityscapesCategoryId


class CityscapesClass(PanopticClass):
    """
    The 19 classes of the Cityscapes benchmarks, numbered 0 to 18 as models output them: 11 stuff classes, then 8
    things.

    The value is the ``trainId`` in ``labels.py`` of https://github.com/mcordts/cityscapesScripts.
    """

    ROAD = 0
    SIDEWALK = 1
    BUILDING = 2
    WALL = 3
    FENCE = 4
    POLE = 5
    TRAFFIC_LIGHT = 6
    TRAFFIC_SIGN = 7
    VEGETATION = 8
    TERRAIN = 9
    SKY = 10
    PERSON = 11
    RIDER = 12
    CAR = 13
    TRUCK = 14
    BUS = 15
    TRAIN = 16
    MOTORCYCLE = 17
    BICYCLE = 18

    @property
    @override
    def is_thing(self) -> bool:
        """
        Whether the class is a thing.

        Returns
        -------
        bool
            True from ``PERSON``, the first of the things.
        """
        return self >= CityscapesClass.PERSON

    @property
    @override
    def category_id(self) -> int:
        """
        Number of the class in the annotation files of the dataset.

        Returns
        -------
        int
            Value of the ``CityscapesCategoryId`` of the same name.
        """
        return CityscapesCategoryId[self.name].value
