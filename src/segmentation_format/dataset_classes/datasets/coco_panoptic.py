from typing import override

from ..base import PanopticClass
from ..category_ids import CocoPanopticCategoryId


class CocoPanopticClass(PanopticClass):
    """
    The 133 classes of COCO panoptic segmentation, numbered 0 to 132 as panoptic models output them: the 80 things of
    ``Coco80Class``, with the same values, then 53 stuff classes.

    The order is that of ``panoptic_coco_categories.json`` of https://github.com/cocodataset/panopticapi. The suffixes
    ``_STUFF``, ``_OTHER`` and ``_MERGED`` are part of the dataset's names.
    """

    PERSON = 0
    BICYCLE = 1
    CAR = 2
    MOTORCYCLE = 3
    AIRPLANE = 4
    BUS = 5
    TRAIN = 6
    TRUCK = 7
    BOAT = 8
    TRAFFIC_LIGHT = 9
    FIRE_HYDRANT = 10
    STOP_SIGN = 11
    PARKING_METER = 12
    BENCH = 13
    BIRD = 14
    CAT = 15
    DOG = 16
    HORSE = 17
    SHEEP = 18
    COW = 19
    ELEPHANT = 20
    BEAR = 21
    ZEBRA = 22
    GIRAFFE = 23
    BACKPACK = 24
    UMBRELLA = 25
    HANDBAG = 26
    TIE = 27
    SUITCASE = 28
    FRISBEE = 29
    SKIS = 30
    SNOWBOARD = 31
    SPORTS_BALL = 32
    KITE = 33
    BASEBALL_BAT = 34
    BASEBALL_GLOVE = 35
    SKATEBOARD = 36
    SURFBOARD = 37
    TENNIS_RACKET = 38
    BOTTLE = 39
    WINE_GLASS = 40
    CUP = 41
    FORK = 42
    KNIFE = 43
    SPOON = 44
    BOWL = 45
    BANANA = 46
    APPLE = 47
    SANDWICH = 48
    ORANGE = 49
    BROCCOLI = 50
    CARROT = 51
    HOT_DOG = 52
    PIZZA = 53
    DONUT = 54
    CAKE = 55
    CHAIR = 56
    COUCH = 57
    POTTED_PLANT = 58
    BED = 59
    DINING_TABLE = 60
    TOILET = 61
    TV = 62
    LAPTOP = 63
    MOUSE = 64
    REMOTE = 65
    KEYBOARD = 66
    CELL_PHONE = 67
    MICROWAVE = 68
    OVEN = 69
    TOASTER = 70
    SINK = 71
    REFRIGERATOR = 72
    BOOK = 73
    CLOCK = 74
    VASE = 75
    SCISSORS = 76
    TEDDY_BEAR = 77
    HAIR_DRIER = 78
    TOOTHBRUSH = 79
    BANNER = 80
    BLANKET = 81
    BRIDGE = 82
    CARDBOARD = 83
    COUNTER = 84
    CURTAIN = 85
    DOOR_STUFF = 86
    FLOOR_WOOD = 87
    FLOWER = 88
    FRUIT = 89
    GRAVEL = 90
    HOUSE = 91
    LIGHT = 92
    MIRROR_STUFF = 93
    NET = 94
    PILLOW = 95
    PLATFORM = 96
    PLAYINGFIELD = 97
    RAILROAD = 98
    RIVER = 99
    ROAD = 100
    ROOF = 101
    SAND = 102
    SEA = 103
    SHELF = 104
    SNOW = 105
    STAIRS = 106
    TENT = 107
    TOWEL = 108
    WALL_BRICK = 109
    WALL_STONE = 110
    WALL_TILE = 111
    WALL_WOOD = 112
    WATER_OTHER = 113
    WINDOW_BLIND = 114
    WINDOW_OTHER = 115
    TREE_MERGED = 116
    FENCE_MERGED = 117
    CEILING_MERGED = 118
    SKY_OTHER_MERGED = 119
    CABINET_MERGED = 120
    TABLE_MERGED = 121
    FLOOR_OTHER_MERGED = 122
    PAVEMENT_MERGED = 123
    MOUNTAIN_MERGED = 124
    GRASS_MERGED = 125
    DIRT_MERGED = 126
    PAPER_MERGED = 127
    FOOD_OTHER_MERGED = 128
    BUILDING_OTHER_MERGED = 129
    ROCK_MERGED = 130
    WALL_OTHER_MERGED = 131
    RUG_MERGED = 132

    @property
    @override
    def is_thing(self) -> bool:
        """
        Whether the class is a thing.

        Returns
        -------
        bool
            True up to ``TOOTHBRUSH``, the last of the things.
        """
        return self <= CocoPanopticClass.TOOTHBRUSH

    @property
    @override
    def category_id(self) -> int:
        """
        Number of the class in the annotation files of the dataset.

        Returns
        -------
        int
            Value of the ``CocoPanopticCategoryId`` of the same name.
        """
        return CocoPanopticCategoryId[self.name].value
