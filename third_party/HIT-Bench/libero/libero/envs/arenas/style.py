FLOOR_STYLE = {"dig-gray": "smooth_light_gray_plaster.png"}
WALL_STYLE = {"light-gray-plaster": "light-gray-plaster.png"}


STYLE_MAPPING = {"floor": FLOOR_STYLE, "wall": WALL_STYLE}


def get_texture_filename(type, style):
    assert type in STYLE_MAPPING.keys()
    assert style in STYLE_MAPPING[type].keys()
    return STYLE_MAPPING[type][style]
