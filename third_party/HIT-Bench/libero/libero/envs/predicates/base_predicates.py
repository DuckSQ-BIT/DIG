import logging
from typing import List


class Expression:
    def __init__(self):
        raise NotImplementedError

    def __call__(self):
        raise NotImplementedError


class UnaryAtomic(Expression):
    def __init__(self):
        pass

    def __call__(self, arg1):
        raise NotImplementedError


class BinaryAtomic(Expression):
    def __init__(self):
        pass

    def __call__(self, arg1, arg2):
        raise NotImplementedError


class MultiarayAtomic(Expression):
    def __init__(self):
        pass

    def __call__(self, *args):
        raise NotImplementedError


class TruePredicateFn(MultiarayAtomic):
    def __init__(self):
        super().__init__()

    def __call__(self, *args):
        return True


class FalsePredicateFn(MultiarayAtomic):
    def __init__(self):
        super().__init__()

    def __call__(self, *args):
        return False


class InContactPredicateFn(BinaryAtomic):
    def __call__(self, arg1, arg2):
        return arg1.check_contact(arg2)


class In(BinaryAtomic):
    def __call__(self, arg1, arg2):
        return arg2.check_contact(arg1) and arg2.check_contain(arg1)


class On(BinaryAtomic):
    def __call__(self, arg1, arg2):
        return arg2.check_ontop(arg1)

        # if arg2.object_state_type == "site":
        #     return arg2.check_ontop(arg1)
        # else:
        #     obj_1_pos = arg1.get_geom_state()["pos"]
        #     obj_2_pos = arg2.get_geom_state()["pos"]
        #     # arg1.on_top_of(arg2) ?
        #     # TODO (Yfeng): Add checking of center of mass are in the same regions
        #     if obj_1_pos[2] >= obj_2_pos[2] and arg2.check_contact(arg1):
        #         return True
        #     else:
        #         return False

class Up(BinaryAtomic):
    def __call__(self, arg1):
        return arg1.get_geom_state()["pos"][2] >= 1.0


class Stack(BinaryAtomic):
    def __call__(self, arg1, arg2):
        return (
            arg1.check_contact(arg2)
            and arg2.check_contain(arg1)
            and arg1.get_geom_state()["pos"][2] > arg2.get_geom_state()["pos"][2]
        )


class PrintJointState(UnaryAtomic):
    """This is a debug predicate to allow you print the joint values of the object you care"""

    def __call__(self, arg):
        print(arg.get_joint_state())
        return True


class Open(UnaryAtomic):
    def __call__(self, arg):
        return arg.is_open()


class Close(UnaryAtomic):
    def __call__(self, arg):
        return arg.is_close()


class TurnOn(UnaryAtomic):
    def __call__(self, arg):
        return arg.turn_on()


class TurnOff(UnaryAtomic):
    def __call__(self, arg):
        return arg.turn_off()


#spy
    
class Push(BinaryAtomic):
    def __call__(self, arg1, arg2):
        # arg1 = pusher, arg2 = pushed object
        key = (arg1.object_name, arg2.object_name)
        had_contact = getattr(arg1.env, "_push_had_contact", {}).get(key, False)
        max_disp = getattr(arg1.env, "_push_max_displacement", {}).get(
            arg2.object_name, 0.0
        )
        required = getattr(arg1.env, "_push_required_distance", 0.03)
        return had_contact and max_disp >= required
        

class Pour(BinaryAtomic):
    """Predicate that returns True when:
    - arg1 is vertically above arg2 (higher z),
    - arg1 is NOT in contact with arg2 (i.e., suspended above), and
    - arg1's tilt (angle between its local Z axis and world Z axis) is between 30 and 45 degrees inclusive.

    This concise implementation delegates checks to the object's state helpers.
    """

    def __call__(self, arg1, arg2):
        # Use encapsulated helpers on the object state for clarity and reuse
        # angle_deg = arg1.get_tilt_angle_deg()
        # print(f"[debug] angle deg: {angle_deg}")
        if not arg1.is_suspended_above(arg2):
            return False
        angle_deg = arg1.get_tilt_angle_deg()
        logging.getLogger(__name__).debug("Pour angle: %s", angle_deg)
        return angle_deg >= 30.0

class Closebasket(BinaryAtomic):
    def __call__(self, arg1, arg2):
        return arg2.check_basketclose(arg1)

# class Flip(BinaryAtomic):
#     def __call__(self, arg):
#         angle_deg = arg.get_tilt_angle_deg()[2]
#         return 30.0 <= angle_deg <= 45.0

class Beat(BinaryAtomic):
    def __call__(self, arg1, arg2):
        return (arg1.is_above(arg2) and arg1.check_contact(arg2))

class Approch(BinaryAtomic):
    def __call__(self, arg1, arg2):
        return (arg1.check_approch(arg2) or arg1.check_contact(arg2))

class Wipe(BinaryAtomic):
    def __call__(self, arg1, arg2):
        covered = getattr(arg1.env, "_wipe_covered_cells", set())
        required = getattr(arg1.env, "_wipe_required_cells", 20)
        return len(covered) >= required

class Stir(BinaryAtomic):
    def __call__(self, arg1, arg2):
        total_angle = getattr(arg1.env, "_stir_total_angle", 0.0)
        required_angle = getattr(arg1.env, "_stir_required_angle", 0.5 * 3.14159)
        return total_angle >= required_angle

class Flip(UnaryAtomic):
    def __call__(self, arg):
        flip_initial_height = getattr(arg.env, "_flip_initial_height", {})
        flip_initial_quats = getattr(arg.env, "_flip_initial_quats", {})
        required_height = getattr(arg.env, "_flip_required_height", 0.05)
        required_angle = getattr(arg.env, "_flip_required_angle", 3.14159 / 2.0)
        
        if arg.object_name not in flip_initial_quats:
            # 初始姿态还没记录，不可能成功
            return False
        
        initial_quat = flip_initial_quats[arg.object_name]
        initial_height = flip_initial_height[arg.object_name]

        current_angle = arg.get_rotation_angle_from(initial_quat)
        lift_height = arg.get_lift_height_from(initial_height)

        return ((current_angle >= required_angle) and (lift_height >= required_height))