import re

from libero.libero.envs.base_object import OBJECTS_DICT, VISUAL_CHANGE_OBJECTS_DICT

from .site_object import SiteObject
from .target_zones import *
from .dig_objects import *


def get_object_fn(category_name):
    """Return the object class for a given category name with tolerant lookup.

    The code registers object classes using a normalization that may insert
    underscores before digits (e.g. class `Bowl1` -> key `bowl_1`). However
    BDDL/category strings sometimes use `bowl1` (no underscore). This helper
    tries several key variants to be tolerant to both styles and raises a
    clear KeyError listing available keys if none match.
    """
    key = category_name.lower()
    if key in OBJECTS_DICT:
        return OBJECTS_DICT[key]

    # try inserting underscore before trailing digits: bowl1 -> bowl_1
    alt = re.sub(r"(?<=\D)(\d+)$", r"_\1", key)
    if alt in OBJECTS_DICT:
        return OBJECTS_DICT[alt]

    # try removing underscores: white_basket -> whitebasket
    alt2 = key.replace("_", "")
    if alt2 in OBJECTS_DICT:
        return OBJECTS_DICT[alt2]

    # nothing matched; raise informative KeyError
    available = ", ".join(sorted(OBJECTS_DICT.keys()))
    raise KeyError(
        f"Unknown object category '{category_name}'. Tried keys: '{key}', '{alt}', '{alt2}'.\n"
        f"Available object keys: {available}"
    )


def get_object_dict():
    return OBJECTS_DICT
