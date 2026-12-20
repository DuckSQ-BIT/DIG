from .manipulator import Manipulator
from .single_arm import SingleArm
from robosuite.models.robots.robot_model import REGISTERED_ROBOTS

ALL_ROBOTS = REGISTERED_ROBOTS.keys()
ROBOT_CLASS_MAPPING = {"Panda": SingleArm}
BIMANUAL_ROBOTS = set()
