import logging
import robosuite.utils.transform_utils as transform_utils
import numpy as np


class BaseObjectState:
    def __init__(self):
        pass

    def get_geom_state(self):
        raise NotImplementedError

    def check_contact(self, other):
        raise NotImplementedError

    def check_contain(self, other):
        raise NotImplementedError

    def get_joint_state(self):
        raise NotImplementedError

    def is_open(self):
        raise NotImplementedError

    def is_close(self):
        raise NotImplementedError

    def get_size(self):
        raise NotImplementedError

    def check_ontop(self, other):
        raise NotImplementedError


class ObjectState(BaseObjectState):
    def __init__(self, env, object_name, is_fixture=False):
        self.env = env
        self.object_name = object_name
        self.is_fixture = is_fixture
        self.query_dict = (
            self.env.fixtures_dict if self.is_fixture else self.env.objects_dict
        )
        self.object_state_type = "object"
        self.has_turnon_affordance = hasattr(
            self.env.get_object(self.object_name), "turn_on"
        )

    def get_geom_state(self):
        object_pos = self.env.sim.data.body_xpos[self.env.obj_body_id[self.object_name]]
        object_quat = self.env.sim.data.body_xquat[
            self.env.obj_body_id[self.object_name]
        ]
        return {"pos": object_pos, "quat": object_quat}

    def check_contact(self, other):
        object_1 = self.env.get_object(self.object_name)
        object_2 = self.env.get_object(other.object_name)
        return self.env.check_contact(object_1, object_2)

    def check_contain(self, other):
        object_1 = self.env.get_object(self.object_name)
        object_1_position = self.env.sim.data.body_xpos[
            self.env.obj_body_id[self.object_name]
        ]
        object_2 = self.env.get_object(other.object_name)
        object_2_position = self.env.sim.data.body_xpos[
            self.env.obj_body_id[other.object_name]
        ]
        return object_1.in_box(object_1_position, object_2_position)

    def get_joint_state(self):
        # Return None if joint state does not exist
        joint_states = []
        for joint in self.env.get_object(self.object_name).joints:
            qpos_addr = self.env.sim.model.get_joint_qpos_addr(joint)
            joint_states.append(self.env.sim.data.qpos[qpos_addr])
        return joint_states

    def check_ontop(self, other):
        this_object = self.env.get_object(self.object_name)
        this_object_position = self.env.sim.data.body_xpos[
            self.env.obj_body_id[self.object_name]
        ]
        other_object = self.env.get_object(other.object_name)
        other_object_position = self.env.sim.data.body_xpos[
            self.env.obj_body_id[other.object_name]
        ]
        # print(f"debug_xxxx:{np.linalg.norm(this_object_position[:2] - other_object_position[:2])}")
        # print(f"debug_yyyy:{self.check_contact(other)}")
        return (
            (this_object_position[2] <= other_object_position[2])
            and self.check_contact(other)
            and (
                np.linalg.norm(this_object_position[:2] - other_object_position[:2])
                < 0.03
            )
        )

    def check_basketclose(self, other):
        this_object = self.env.get_object(self.object_name)
        this_object_position = self.env.sim.data.body_xpos[
            self.env.obj_body_id[self.object_name]
        ]

        other_object_position = self.env.sim.data.body_xpos[
            self.env.obj_body_id[other.object_name]
        ]
        # print(f"debug_xxxx:{np.linalg.norm(this_object_position[:2] - other_object_position[:2])}")
        # print(f"debug_yyyy:{self.check_contact(other)}")
        half_size = getattr(this_object, "half_basket_size", np.array([0.02, 0.02, 0.02]))
        ub = this_object_position[:2] + half_size[:2]
        lb = this_object_position[:2] - half_size[:2]
        return (
            (this_object_position[2] <= other_object_position[2])
            and self.check_contact(other)
            and (
                np.all(other_object_position[:2] > lb) and np.all(other_object_position[:2] < ub)
            )
        )

    def set_joint(self, qpos=1.5):
        for joint in self.env.get_object(self.object_name).joints:
            self.env.sim.data.set_joint_qpos(joint, qpos)

    def is_open(self):
        for joint in self.env.get_object(self.object_name).joints:
            qpos_addr = self.env.sim.model.get_joint_qpos_addr(joint)
            qpos = self.env.sim.data.qpos[qpos_addr]
            if self.env.get_object(self.object_name).is_open(qpos):
                return True
        return False

    def is_close(self):
        for joint in self.env.get_object(self.object_name).joints:
            qpos_addr = self.env.sim.model.get_joint_qpos_addr(joint)
            qpos = self.env.sim.data.qpos[qpos_addr]
            if not (self.env.get_object(self.object_name).is_close(qpos)):
                return False
        return True

    def turn_on(self):
        for joint in self.env.get_object(self.object_name).joints:
            qpos_addr = self.env.sim.model.get_joint_qpos_addr(joint)
            qpos = self.env.sim.data.qpos[qpos_addr]
            if self.env.get_object(self.object_name).turn_on(qpos):
                return True
        return False

    def turn_off(self):
        for joint in self.env.get_object(self.object_name).joints:
            qpos_addr = self.env.sim.model.get_joint_qpos_addr(joint)
            qpos = self.env.sim.data.qpos[qpos_addr]
            if not (self.env.get_object(self.object_name).turn_off(qpos)):
                return False
        return True

    def update_state(self):
        if self.has_turnon_affordance:
            self.turn_on()
    
    def is_above(self, other, margin=1e-3):
        """Return True if this object is vertically above `other` by `margin`."""
        pos1 = np.array(self.get_geom_state()["pos"])
        pos2 = np.array(other.get_geom_state()["pos"])
        return pos1[2] > pos2[2] + margin

    def is_suspended_above(self, other, margin=1e-3):
        """Return True if this object is above `other` and not in contact with it.

        If contact checks fail (raise), we conservatively assume suspension (more permissive).
        """
        if not self.is_above(other, margin):
            return False
        # try:
        #     if self.check_contact(other) or other.check_contact(self):
        #         return False
        # except Exception:
        #     # If contact queries fail, assume suspended
        #     pass
        this_object_position = self.env.sim.data.body_xpos[
            self.env.obj_body_id[self.object_name]
        ]
        other_object_position = self.env.sim.data.body_xpos[
            self.env.obj_body_id[other.object_name]
        ]
        if np.linalg.norm(this_object_position[:2] - other_object_position[:2]) > 0.12:
            return False

        return True

    def get_up_vector(self):
        """Return the object's local Z axis (up vector) in world frame as a unit vector."""
        quat = np.array(self.get_geom_state()["quat"])
        try:
            quat_xyzw = transform_utils.convert_quat(quat, to="xyzw")
            rot = transform_utils.quat2mat(quat_xyzw)
            up = rot[:, 2]
        except Exception:
            # Fallback quaternion rotation of [0,0,1]
            w, x, y, z = quat
            qvec = np.array([x, y, z])
            v = np.array([0.0, 0.0, 1.0])
            t = 2.0 * np.cross(qvec, v)
            up = v + w * t + np.cross(qvec, t)
        norm = np.linalg.norm(up) + 1e-8
        return up / norm

    def get_tilt_angle_deg(self):
        """Return tilt angle in degrees between the object's up vector and world Z axis."""
        up = self.get_up_vector()
        world_z = np.array([0.0, 0.0, 1.0])
        dot = float(
            np.dot(up, world_z) / ((np.linalg.norm(up) * np.linalg.norm(world_z)) + 1e-8)
        )
        dot = float(np.clip(dot, -1.0, 1.0))
        angle_deg = float(np.degrees(np.arccos(dot)))
        return angle_deg
    
    # sq
    def check_approch(self, other, margin=0.20):
        pos1 = np.array(self.get_geom_state()["pos"])
        pos2 = np.array(other.get_geom_state()["pos"])
        if np.linalg.norm(pos1[:2] - pos2[:2]) < margin:
            return True
        else:
            return False

    def is_wiping_on(self, other, height_margin=0.08):
        """
        判断 self（刷子）是否正在擦拭 other（盘子/托盘）。
        条件：刷子在盘子上方 height_margin 范围内（接触或悬空均可），
            且刷子 xy 坐标在盘子的 half_wipe_size 范围内。
        返回：满足条件时返回刷子当前 xy 坐标 (np.array shape=(2,))，否则返回 None。
        """
        brush_pos = np.array(self.get_geom_state()["pos"])
        plate_pos = np.array(other.get_geom_state()["pos"])

        # 条件1：刷子在盘子上方且高度差在容差内
        height_diff = brush_pos[2] - plate_pos[2]
        if not (0 <= height_diff <= height_margin):
            # 也允许轻微接触（height_diff 稍小于0但在容差内）
            if not (-0.01 <= height_diff <= height_margin):
                return None

        # 条件2：刷子 xy 在盘子范围内
        other_object = self.env.get_object(other.object_name)
        half_size = getattr(other_object, "half_wipe_size", np.array([0.08, 0.08]))
        xy_diff = np.abs(brush_pos[:2] - plate_pos[:2])
        if not np.all(xy_diff < half_size[:2]):
            return None

        return brush_pos[:2].copy()

    def is_stirring_on(self, other, height_margin=0.10, min_radius=0.005, max_radius=0.15):
        """
        判断 self（棍子）是否正在 other（盘子）上方搅拌。
        使用棍子底端（tip）位置而非重心，以正确处理倾斜搅拌的情况。
        条件：
        1. 棍子底端在盘子上方，高度差在 [-0.02, height_margin] 内
        2. 棍子底端与盘子中心的 xy 距离在 [min_radius, max_radius] 内
        返回：满足条件时返回当前方位角（float, 弧度），否则返回 None。
        """
        stick_pos = np.array(self.get_geom_state()["pos"])
        plate_pos = np.array(other.get_geom_state()["pos"])

        # 获取棍子底端位置
        stick_object = self.env.get_object(self.object_name)
        tip_offset = getattr(stick_object, "stir_tip_offset", np.array([0.0, 0.0, -0.02]))
        quat = np.array(self.get_geom_state()["quat"]) # [w, x, y, z]
        try:
            quat_xyzw = transform_utils.convert_quat(quat, to="xyzw")
            rot = transform_utils.quat2mat(quat_xyzw)
            tip_pos = stick_pos + rot @ tip_offset
            logging.getLogger(__name__).debug("Stir tip position: %s", tip_pos)
        except Exception:
            tip_pos = stick_pos  # fallback 用重心

        # 条件1：高度判断（底端在盘子上方）
        height_diff = tip_pos[2] - plate_pos[2]
        if not (-0.02 <= height_diff <= height_margin):
            return None

        # 条件2：xy 距离判断
        dx = tip_pos[0] - plate_pos[0]
        dy = tip_pos[1] - plate_pos[1]
        radius = float(np.sqrt(dx ** 2 + dy ** 2))
        if not (min_radius <= radius <= max_radius):
            return None

        return float(np.arctan2(dy, dx))

    def get_rotation_angle_from(self, initial_quat):

        current_quat = np.array(self.get_geom_state()["quat"])  # [w, x, y, z]
        
        # 归一化
        q0 = initial_quat / (np.linalg.norm(initial_quat) + 1e-8)
        q1 = current_quat / (np.linalg.norm(current_quat) + 1e-8)
        
        # 计算相对旋转：q_rel = q1 * q0^(-1)
        # q0^(-1) = [w, -x, -y, -z] （单位四元数的逆）
        w0, x0, y0, z0 = q0
        w1, x1, y1, z1 = q1
        
        # 四元数乘法 q1 * q0_inv
        w0_inv, x0_inv, y0_inv, z0_inv = w0, -x0, -y0, -z0
        w_rel = w1*w0_inv - x1*x0_inv - y1*y0_inv - z1*z0_inv
        
        # 提取旋转角度
        w_rel = float(np.clip(w_rel, -1.0, 1.0))
        angle = 2.0 * np.arccos(abs(w_rel))
        return float(angle)

    def get_lift_height_from(self, initial_height):

        current_height = np.array(self.get_geom_state()["pos"])[2]
        
        # 归一化
        lift_height = current_height - initial_height

        return float(lift_height)

class SiteObjectState(BaseObjectState):
    """
    This is to make site based objects to have the same API as normal Object State.
    """

    def __init__(self, env, object_name, parent_name, is_fixture=False):
        self.env = env
        self.object_name = object_name
        self.parent_name = parent_name
        self.is_fixture = self.parent_name in self.env.fixtures_dict
        self.query_dict = (
            self.env.fixtures_dict if self.is_fixture else self.env.objects_dict
        )
        self.object_state_type = "site"

    def get_geom_state(self):
        object_pos = self.env.sim.data.get_site_xpos(self.object_name)
        object_quat = transform_utils.mat2quat(
            self.env.sim.data.get_site_xmat(self.object_name)
        )
        return {"pos": object_pos, "quat": object_quat}

    def check_contain(self, other):
        this_object = self.env.object_sites_dict[self.object_name]
        this_object_position = self.env.sim.data.get_site_xpos(self.object_name)
        this_object_mat = self.env.sim.data.get_site_xmat(self.object_name)

        other_object = self.env.get_object(other.object_name)
        other_object_position = self.env.sim.data.body_xpos[
            self.env.obj_body_id[other.object_name]
        ]
        return this_object.in_box(
            this_object_position, this_object_mat, other_object_position
        )

    def check_contact(self, other):
        """
        There is no dynamics for site objects, so we return true all the time.
        """
        return True

    def check_ontop(self, other):
        this_object = self.env.object_sites_dict[self.object_name]
        if hasattr(this_object, "under"):
            this_object_position = self.env.sim.data.get_site_xpos(self.object_name)
            this_object_mat = self.env.sim.data.get_site_xmat(self.object_name)
            other_object = self.env.get_object(other.object_name)
            other_object_position = self.env.sim.data.body_xpos[
                self.env.obj_body_id[other.object_name]
            ]
            # print(self.object_name, this_object_position)
            # print(other_object_position)

            parent_object = self.env.get_object(self.parent_name)
            if parent_object is None:
                return this_object.under(
                    this_object_position, this_object_mat, other_object_position
                )
            else:
                return this_object.under(
                    this_object_position, this_object_mat, other_object_position
                ) and self.env.check_contact(parent_object, other_object)
        else:
            return True

    def set_joint(self, qpos=1.5):
        for joint in self.env.object_sites_dict[self.object_name].joints:
            self.env.sim.data.set_joint_qpos(joint, qpos)

    def is_open(self):
        for joint in self.env.object_sites_dict[self.object_name].joints:
            qpos_addr = self.env.sim.model.get_joint_qpos_addr(joint)
            qpos = self.env.sim.data.qpos[qpos_addr]
            if self.env.get_object(self.parent_name).is_open(qpos):
                return True
        return False

    def is_close(self):
        for joint in self.env.object_sites_dict[self.object_name].joints:
            qpos_addr = self.env.sim.model.get_joint_qpos_addr(joint)
            qpos = self.env.sim.data.qpos[qpos_addr]
            if not (self.env.get_object(self.parent_name).is_close(qpos)):
                return False
        return True
    
    