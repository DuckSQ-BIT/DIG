"""Object models used by the two DIG suites."""
import pathlib
import re

import numpy as np
from robosuite.models.objects import MujocoXMLObject
from robosuite.utils.mjcf_utils import xml_path_completion

from libero.libero.envs.base_object import register_object

absolute_path = pathlib.Path(__file__).resolve().parents[2]


class DigObject(MujocoXMLObject):
    def __init__(
        self,
        fname,  # 关键修改：参数名从 xml_path 改为 fname
        name,
        joints=[dict(type="free", damping="0.0005")],
        obj_type="all",
        duplicate_collision_geoms=True
    ):
        # 调用祖父类MujocoXMLObject的__init__，使用正确的参数名 fname
        super().__init__(
            fname=fname,  # 这里改为 fname
            name=name,
            joints=joints,
            obj_type=obj_type,
            duplicate_collision_geoms=duplicate_collision_geoms,
        )
        # 其他属性定义保持不变
        self.category_name = "_".join(
            re.sub(r"([A-Z])", r" \1", self.__class__.__name__).split()
        ).lower()
        self.object_properties = {"vis_site_names": {}}


class DigObject_Container(MujocoXMLObject):
    def __init__(
        self,
        fname,  # 关键修改：参数名从 xml_path 改为 fname
        name,
        joints=[dict(type="free", damping="0.0005")],
        obj_type="all",
        duplicate_collision_geoms=True
    ):
        # 调用祖父类MujocoXMLObject的__init__，使用正确的参数名 fname
        super().__init__(
            fname=fname,  # 这里改为 fname
            name=name,
            joints=joints,
            obj_type=obj_type,
            duplicate_collision_geoms=duplicate_collision_geoms,
        )
        # 其他属性定义保持不变
        self.category_name = "_".join(
            re.sub(r"([A-Z])", r" \1", self.__class__.__name__).split()
        ).lower()
        self.object_properties = {"vis_site_names": {}}
        self.half_basket_size = np.array([0.08, 0.08, 0.05])

    def in_box(self, this_position, other_position):
        """
        判断 other_position 是否在篮子内部区域。
        this_position: white_basket2 的世界坐标 (3,)
        other_position: 目标物体的世界坐标 (3,)
        basket_half_size: 根据你的 white_basket2 实际尺寸填写，单位米
        """
        # 根据 white_basket2 的实际内腔尺寸填写，[x半长, y半长, z半高]
        basket_half_size = self.half_basket_size

        ub = this_position + basket_half_size
        lb = this_position - basket_half_size
        lb[2] -= 0.01  # z轴下界稍微放宽，防止物体底部恰好贴边时漏判

        return np.all(other_position > lb) and np.all(other_position < ub)


@register_object
class WhiteBasket(DigObject_Container):
    def __init__(self,name):
        super().__init__(
            xml_path_completion(f"{absolute_path}/assets/dig_objects/white_basket.xml"),
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=True,)
        self.rotation = {
            "z": (np.pi, np.pi),
        }
        self.rotation_axis = "z"


@register_object
class GrayBasket(DigObject_Container):
    def __init__(self,name):
        super().__init__(
            xml_path_completion(f"{absolute_path}/assets/dig_objects/gray_basket.xml"),
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=True,)
        self.rotation = {
            "z": (np.pi, np.pi),
        }
        self.rotation_axis = "z"


@register_object
class BlueBasket2(DigObject_Container):
    def __init__(self,name):
        super().__init__(
            xml_path_completion(f"{absolute_path}/assets/dig_objects/blue_basket2.xml"),
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=True,)
        self.rotation = {
            "z": (0, 0),
        }
        self.rotation_axis = "z"
        self.half_basket_size = np.array([0.13, 0.09, 0.035])


@register_object
class Bowl1(DigObject):
    def __init__(self,name):
        super().__init__(
            xml_path_completion(f"{absolute_path}/assets/dig_objects/bowl1.xml"),
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=True,)
        self.rotation = {
            "z": (np.pi, np.pi),
        }
        self.rotation_axis = "z"


@register_object
class Bowl3(DigObject):
    def __init__(self,name):
        super().__init__(
            xml_path_completion(f"{absolute_path}/assets/dig_objects/bowl3.xml"),
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=True,)
        self.rotation = {
            "z": (np.pi, np.pi),
        }
        self.rotation_axis = "z"


@register_object
class Plate1(DigObject):
    def __init__(self,name):
        super().__init__(
            xml_path_completion(f"{absolute_path}/assets/dig_objects/plate1.xml"),
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=True,)
        self.rotation = {
            "z": (np.pi, np.pi),
        }
        self.rotation_axis = "z"


@register_object
class Plate2(DigObject):
    def __init__(self,name):
        super().__init__(
            xml_path_completion(f"{absolute_path}/assets/dig_objects/plate2.xml"),
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=True,)
        self.rotation = {
            "z": (np.pi, np.pi),
        }
        self.rotation_axis = "z"
        self.half_wipe_size = np.array([0.09, 0.09])


@register_object
class Stick1(DigObject):
    def __init__(self,name):
        super().__init__(
            xml_path_completion(f"{absolute_path}/assets/dig_objects/stick1.xml"),
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=True,)
        self.rotation = {
            "z": (np.pi, np.pi),
        }
        self.rotation_axis = "z"
        self.stir_tip_offset = np.array([0.0, 0.0, -0.06])


@register_object
class Car7(DigObject):
    def __init__(self,name):
        super().__init__(
            xml_path_completion(f"{absolute_path}/assets/dig_objects/car7.xml"),
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=True,)
        self.rotation = {
            "z": (np.pi, np.pi),
        }
        self.rotation_axis = "z"


@register_object
class Block2(DigObject):
    def __init__(self,name):
        super().__init__(
            xml_path_completion(f"{absolute_path}/assets/dig_objects/block2.xml"),
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=True,)
        self.rotation = {
            "z": (np.pi, np.pi),
        }
        self.rotation_axis = "z"


@register_object
class Block4(DigObject):
    def __init__(self,name):
        super().__init__(
            xml_path_completion(f"{absolute_path}/assets/dig_objects/block4.xml"),
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=True,)
        self.rotation = {
            "z": (np.pi, np.pi),
        }
        self.rotation_axis = "z"


@register_object
class Brush3(DigObject):
    def __init__(self,name):
        super().__init__(
            xml_path_completion(f"{absolute_path}/assets/dig_objects/brush3.xml"),
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=True,)
        self.rotation = {
            "z": (np.pi, np.pi),
        }
        self.rotation_axis = "z"


@register_object
class Brush4(DigObject):
    def __init__(self,name):
        super().__init__(
            xml_path_completion(f"{absolute_path}/assets/dig_objects/brush4.xml"),
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=True,)
        self.rotation = {
            "z": (np.pi, np.pi),
        }
        self.rotation_axis = "z"


@register_object
class Tray6(DigObject):
    def __init__(self,name):
        super().__init__(
            xml_path_completion(f"{absolute_path}/assets/dig_objects/tray6.xml"),
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=True,)
        self.rotation = {
            "z": (np.pi, np.pi),
        }
        self.rotation_axis = "z"
        self.half_wipe_size = np.array([0.11, 0.15])


@register_object
class Drum(DigObject):
    def __init__(self,name):
        super().__init__(
            xml_path_completion(f"{absolute_path}/assets/dig_objects/drum.xml"),
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=True,)
        self.rotation = {
            "z": (np.pi, np.pi),
        }
        self.rotation_axis = "z"


@register_object
class Shovel2(DigObject):
    def __init__(self,name):
        super().__init__(
            xml_path_completion(f"{absolute_path}/assets/dig_objects/shovel2.xml"),
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=True,)
        self.rotation = {
            "z": (np.pi, np.pi),
        }
        self.rotation_axis = "z"


@register_object
class Cup6(DigObject):
    def __init__(self,name):
        super().__init__(
            xml_path_completion(f"{absolute_path}/assets/dig_objects/cup6.xml"),
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=True,)
        self.rotation = {
            "z": (np.pi, np.pi),
        }
        self.rotation_axis = "z"


@register_object
class Lid2(DigObject):
    def __init__(self,name):
        super().__init__(
            xml_path_completion(f"{absolute_path}/assets/dig_objects/lid2.xml"),
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=True,)
        self.rotation = {
            "z": (np.pi, np.pi),
        }
        self.rotation_axis = "z"


@register_object
class PlasticRake(DigObject):
    def __init__(self,name):
        super().__init__(
            xml_path_completion(f"{absolute_path}/assets/dig_objects/plastic_rake.xml"),
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=True,)
        self.rotation = {
            "z": (np.pi, np.pi),
        }
        self.rotation_axis = "z"


@register_object
class PlasticStarfish(DigObject):
    def __init__(self,name):
        super().__init__(
            xml_path_completion(f"{absolute_path}/assets/dig_objects/plastic_starfish.xml"),
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=True,)
        self.rotation = {
            "z": (np.pi, np.pi),
        }
        self.rotation_axis = "z"
