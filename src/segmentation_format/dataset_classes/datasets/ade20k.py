from typing import override

from ..base import PanopticClass


class Ade20kClass(PanopticClass):
    """
    The 150 classes of ADE20K scene parsing (SceneParse150), numbered 0 to 149 as models output them: 100 things and 50
    stuff classes.

    The annotation files number the classes 1 to 150, with 0 for unlabeled pixels. Names are the first of the synonyms
    the dataset gives, as the published checkpoints spell them, and the things are those of the panoptic benchmark, from
    ``register_ade20k_panoptic.py`` of https://github.com/facebookresearch/Mask2Former.
    """

    WALL = 0
    BUILDING = 1
    SKY = 2
    FLOOR = 3
    TREE = 4
    CEILING = 5
    ROAD = 6
    BED = 7
    WINDOWPANE = 8
    GRASS = 9
    CABINET = 10
    SIDEWALK = 11
    PERSON = 12
    EARTH = 13
    DOOR = 14
    TABLE = 15
    MOUNTAIN = 16
    PLANT = 17
    CURTAIN = 18
    CHAIR = 19
    CAR = 20
    WATER = 21
    PAINTING = 22
    SOFA = 23
    SHELF = 24
    HOUSE = 25
    SEA = 26
    MIRROR = 27
    RUG = 28
    FIELD = 29
    ARMCHAIR = 30
    SEAT = 31
    FENCE = 32
    DESK = 33
    ROCK = 34
    WARDROBE = 35
    LAMP = 36
    BATHTUB = 37
    RAILING = 38
    CUSHION = 39
    BASE = 40
    BOX = 41
    COLUMN = 42
    SIGNBOARD = 43
    CHEST_OF_DRAWERS = 44
    COUNTER = 45
    SAND = 46
    SINK = 47
    SKYSCRAPER = 48
    FIREPLACE = 49
    REFRIGERATOR = 50
    GRANDSTAND = 51
    PATH = 52
    STAIRS = 53
    RUNWAY = 54
    CASE = 55
    POOL_TABLE = 56
    PILLOW = 57
    SCREEN_DOOR = 58
    STAIRWAY = 59
    RIVER = 60
    BRIDGE = 61
    BOOKCASE = 62
    BLIND = 63
    COFFEE_TABLE = 64
    TOILET = 65
    FLOWER = 66
    BOOK = 67
    HILL = 68
    BENCH = 69
    COUNTERTOP = 70
    STOVE = 71
    PALM = 72
    KITCHEN_ISLAND = 73
    COMPUTER = 74
    SWIVEL_CHAIR = 75
    BOAT = 76
    BAR = 77
    ARCADE_MACHINE = 78
    HOVEL = 79
    BUS = 80
    TOWEL = 81
    LIGHT = 82
    TRUCK = 83
    TOWER = 84
    CHANDELIER = 85
    AWNING = 86
    STREETLIGHT = 87
    BOOTH = 88
    TELEVISION_RECEIVER = 89
    AIRPLANE = 90
    DIRT_TRACK = 91
    APPAREL = 92
    POLE = 93
    LAND = 94
    BANNISTER = 95
    ESCALATOR = 96
    OTTOMAN = 97
    BOTTLE = 98
    BUFFET = 99
    POSTER = 100
    STAGE = 101
    VAN = 102
    SHIP = 103
    FOUNTAIN = 104
    CONVEYER_BELT = 105
    CANOPY = 106
    WASHER = 107
    PLAYTHING = 108
    SWIMMING_POOL = 109
    STOOL = 110
    BARREL = 111
    BASKET = 112
    WATERFALL = 113
    TENT = 114
    BAG = 115
    MINIBIKE = 116
    CRADLE = 117
    OVEN = 118
    BALL = 119
    FOOD = 120
    STEP = 121
    TANK = 122
    TRADE_NAME = 123
    MICROWAVE = 124
    POT = 125
    ANIMAL = 126
    BICYCLE = 127
    LAKE = 128
    DISHWASHER = 129
    SCREEN = 130
    BLANKET = 131
    SCULPTURE = 132
    HOOD = 133
    SCONCE = 134
    VASE = 135
    TRAFFIC_LIGHT = 136
    TRAY = 137
    ASHCAN = 138
    FAN = 139
    PIER = 140
    CRT_SCREEN = 141
    PLATE = 142
    MONITOR = 143
    BULLETIN_BOARD = 144
    SHOWER = 145
    RADIATOR = 146
    GLASS = 147
    CLOCK = 148
    FLAG = 149

    @property
    @override
    def is_thing(self) -> bool:
        """
        Whether the class is a thing.

        Returns
        -------
        bool
            False for the 50 stuff classes, which are scattered over the numbering.
        """
        match self:
            case (
                Ade20kClass.WALL
                | Ade20kClass.BUILDING
                | Ade20kClass.SKY
                | Ade20kClass.FLOOR
                | Ade20kClass.TREE
                | Ade20kClass.CEILING
                | Ade20kClass.ROAD
                | Ade20kClass.GRASS
                | Ade20kClass.SIDEWALK
                | Ade20kClass.EARTH
                | Ade20kClass.MOUNTAIN
                | Ade20kClass.PLANT
                | Ade20kClass.WATER
                | Ade20kClass.HOUSE
                | Ade20kClass.SEA
                | Ade20kClass.RUG
                | Ade20kClass.FIELD
                | Ade20kClass.ROCK
                | Ade20kClass.BASE
                | Ade20kClass.SAND
                | Ade20kClass.SKYSCRAPER
                | Ade20kClass.GRANDSTAND
                | Ade20kClass.PATH
                | Ade20kClass.RUNWAY
                | Ade20kClass.STAIRWAY
                | Ade20kClass.RIVER
                | Ade20kClass.BRIDGE
                | Ade20kClass.BLIND
                | Ade20kClass.HILL
                | Ade20kClass.BAR
                | Ade20kClass.HOVEL
                | Ade20kClass.TOWER
                | Ade20kClass.DIRT_TRACK
                | Ade20kClass.LAND
                | Ade20kClass.ESCALATOR
                | Ade20kClass.BUFFET
                | Ade20kClass.POSTER
                | Ade20kClass.STAGE
                | Ade20kClass.CONVEYER_BELT
                | Ade20kClass.CANOPY
                | Ade20kClass.SWIMMING_POOL
                | Ade20kClass.WATERFALL
                | Ade20kClass.TENT
                | Ade20kClass.CRADLE
                | Ade20kClass.TANK
                | Ade20kClass.LAKE
                | Ade20kClass.BLANKET
                | Ade20kClass.PIER
                | Ade20kClass.CRT_SCREEN
                | Ade20kClass.SHOWER
            ):
                return False
            case _:
                return True

    @property
    @override
    def category_id(self) -> int:
        """
        Number of the class in the annotation files of the dataset.

        Returns
        -------
        int
            The value plus 1.
        """
        return self.value + 1
