from abc import abstractmethod

from object_detection_format import DatasetClass


class PanopticClass(DatasetClass):
    """
    One class of a segmentation dataset with things and stuff: the base of ``CocoPanopticClass`` and the others.

    Things are countable objects, such as people, whose instances are told apart; stuff, such as sky, is not countable,
    and all its pixels in an image are one segment.
    """

    @property
    @abstractmethod
    def is_thing(self) -> bool:
        """
        Whether the class is a thing.

        Returns
        -------
        bool
            False for stuff.
        """
        raise NotImplementedError
