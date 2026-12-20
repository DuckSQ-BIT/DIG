from .gripper_model import GripperModel
from .gripper_factory import gripper_factory
from .panda_gripper import PandaGripper
from .null_gripper import NullGripper

GRIPPER_MAPPING = {"PandaGripper": PandaGripper, None: NullGripper}
ALL_GRIPPERS = GRIPPER_MAPPING.keys()
