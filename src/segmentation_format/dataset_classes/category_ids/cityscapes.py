from enum import IntEnum


class CityscapesCategoryId(IntEnum):
    """
    The numbers 7 to 33, with gaps, that Cityscapes annotation files give the classes of ``CityscapesClass``.

    They are the ``id`` in ``labels.py`` of https://github.com/mcordts/cityscapesScripts.
    """

    ROAD = 7
    SIDEWALK = 8
    BUILDING = 11
    WALL = 12
    FENCE = 13
    POLE = 17
    TRAFFIC_LIGHT = 19
    TRAFFIC_SIGN = 20
    VEGETATION = 21
    TERRAIN = 22
    SKY = 23
    PERSON = 24
    RIDER = 25
    CAR = 26
    TRUCK = 27
    BUS = 28
    TRAIN = 31
    MOTORCYCLE = 32
    BICYCLE = 33
