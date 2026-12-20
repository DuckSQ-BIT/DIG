import numpy as np
from robosuite.utils.mjcf_utils import new_site

from libero.libero.envs.bddl_base_domain import BDDLBaseDomain, register_problem
from libero.libero.envs.robots import *
from libero.libero.envs.objects import *
from libero.libero.envs.predicates import *
from libero.libero.envs.regions import *
from libero.libero.envs.utils import rectangle2xyrange


@register_problem
class Libero_Kitchen_Tabletop_Manipulation(BDDLBaseDomain):
    def __init__(self, bddl_file_name, *args, **kwargs):
        self.workspace_name = "kitchen_table"
        self.visualization_sites_list = []
        if "table_full_size" in kwargs:
            self.kitchen_table_full_size = kwargs["table_full_size"]
        else:
            # self.kitchen_table_full_size = (1.0, 1.2, 0.05)
            self.kitchen_table_full_size = (0.92, 1.62, 0.05)
        self.kitchen_table_offset = (0.0, 0, 0.91)
        # For z offset of environment fixtures
        self.z_offset = 0.01 - self.kitchen_table_full_size[2]
        kwargs.update(
            {"robots": [f"Mounted{robot_name}" for robot_name in kwargs["robots"]]}
        )
        kwargs.update({"workspace_offset": self.kitchen_table_offset})
        kwargs["arena_type"] = "table"
        if kwargs.get("scene_xml") is None:
            kwargs["scene_xml"] = "scenes/libero_tabletop_base_style.xml"
        if kwargs.get("scene_properties") is None:
            kwargs["scene_properties"] = {"floor_style": "dig-gray"}

        self._wipe_covered_cells = set()
        self._wipe_grid_size = 0.015   # 网格精度，单位米，可调
        self._wipe_required_cells = 20  # 需要覆盖的格子数，即难度阈值，可调
        self._stir_total_angle = 0.0
        self._stir_last_angle = None
        self._stir_required_angle = 0.5 * 3.14159
        self._flip_initial_height = {}   # {物体名: 初始高度}
        self._flip_initial_quats = {}   # {物体名: 初始四元数}
        self._flip_required_height = 0.05
        self._flip_required_angle = 1.05 * 3.14159 / 2.0  # 默认 90°，可调
        self._push_initial_pos = {}
        self._push_max_displacement = {}
        self._push_had_contact = {}
        self._push_required_distance = 0.02

        super().__init__(bddl_file_name, *args, **kwargs)

    def _load_fixtures_in_arena(self, mujoco_arena):
        """Nothing extra to load in this simple problem."""
        for fixture_category in list(self.parsed_problem["fixtures"].keys()):
            if fixture_category == "kitchen_table":
                continue
            for fixture_instance in self.parsed_problem["fixtures"][fixture_category]:
                self.fixtures_dict[fixture_instance] = get_object_fn(fixture_category)(
                    name=fixture_instance,
                    joints=None,
                )

    def _load_objects_in_arena(self, mujoco_arena):
        objects_dict = self.parsed_problem["objects"]
        for category_name in objects_dict.keys():
            for object_name in objects_dict[category_name]:
                self.objects_dict[object_name] = get_object_fn(category_name)(
                    name=object_name
                )

    def _load_sites_in_arena(self, mujoco_arena):
        # Create site objects
        object_sites_dict = {}
        region_dict = self.parsed_problem["regions"]
        for object_region_name in list(region_dict.keys()):

            if "kitchen_table" in object_region_name:
                ranges = region_dict[object_region_name]["ranges"][0]
                assert ranges[2] >= ranges[0] and ranges[3] >= ranges[1]
                zone_size = ((ranges[2] - ranges[0]) / 2, (ranges[3] - ranges[1]) / 2)
                zone_centroid_xy = (
                    (ranges[2] + ranges[0]) / 2 + self.workspace_offset[0],
                    (ranges[3] + ranges[1]) / 2 + self.workspace_offset[1],
                )
                target_zone = TargetZone(
                    name=object_region_name,
                    rgba=region_dict[object_region_name]["rgba"],
                    zone_size=zone_size,
                    z_offset=self.workspace_offset[2],
                    zone_centroid_xy=zone_centroid_xy,
                )
                object_sites_dict[object_region_name] = target_zone
                mujoco_arena.table_body.append(
                    new_site(
                        name=target_zone.name,
                        pos=target_zone.pos + np.array([0.0, 0.0, -0.90]),
                        quat=target_zone.quat,
                        rgba=target_zone.rgba,
                        size=target_zone.size,
                        type="box",
                    )
                )
                continue
            # Otherwise the processing is consistent
            for query_dict in [self.objects_dict, self.fixtures_dict]:
                for (name, body) in query_dict.items():
                    try:
                        if "worldbody" not in list(body.__dict__.keys()):
                            # This is a special case for CompositeObject, we skip this as this is very rare in our benchmark
                            continue
                    except:
                        continue
                    for part in body.worldbody.find("body").findall(".//body"):
                        sites = part.findall(".//site")
                        joints = part.findall("./joint")
                        if sites == []:
                            break
                        for site in sites:
                            site_name = site.get("name")
                            if site_name == object_region_name:
                                object_sites_dict[object_region_name] = SiteObject(
                                    name=site_name,
                                    parent_name=body.name,
                                    joints=[joint.get("name") for joint in joints],
                                    size=site.get("size"),
                                    rgba=site.get("rgba"),
                                    site_type=site.get("type"),
                                    site_pos=site.get("pos"),
                                    site_quat=site.get("quat"),
                                    object_properties=body.object_properties,
                                )
        self.object_sites_dict = object_sites_dict

        # Keep track of visualization objects
        for query_dict in [self.fixtures_dict, self.objects_dict]:
            for name, body in query_dict.items():
                if body.object_properties["vis_site_names"] != {}:
                    self.visualization_sites_list.append(name)

    def _add_placement_initializer(self):
        """Very simple implementation at the moment. Will need to upgrade for other relations later."""
        super()._add_placement_initializer()

    def _check_success(self):
        """
        Check if the goal is achieved. Consider conjunction goals at the moment
        """
        goal_state = self.parsed_problem["goal_state"]
        result = True
        for state in goal_state:
            result = self._eval_predicate(state) and result
        return result

    def _eval_predicate(self, state):
        if len(state) == 3:
            # Checking binary logical predicates
            predicate_fn_name = state[0]
            object_1_name = state[1]
            object_2_name = state[2]
            return eval_predicate_fn(
                predicate_fn_name,
                self.object_states_dict[object_1_name],
                self.object_states_dict[object_2_name],
            )
        elif len(state) == 2:
            # Checking unary logical predicates
            predicate_fn_name = state[0]
            object_name = state[1]
            return eval_predicate_fn(
                predicate_fn_name, self.object_states_dict[object_name]
            )

    def _setup_references(self):
        super()._setup_references()

    def _post_process(self):
        super()._post_process()
        
        # sq
        for state in self.parsed_problem["goal_state"]:
            if len(state) == 3 and (state[0] == "Wipe" or state[0] == "wipe"):
                brush_name = state[1]
                plate_name = state[2]
                if brush_name in self.object_states_dict and plate_name in self.object_states_dict:
                    brush_state = self.object_states_dict[brush_name]
                    plate_state = self.object_states_dict[plate_name]
                    pos = brush_state.is_wiping_on(plate_state)
                    if pos is not None:
                        cx = round(float(pos[0]) / self._wipe_grid_size)
                        cy = round(float(pos[1]) / self._wipe_grid_size)
                        # 中心 + 上下左右共 5 个点
                        for dx, dy in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]:
                            self._wipe_covered_cells.add((cx + dx, cy + dy))

            if len(state) == 3 and (state[0] == "Stir" or state[0] == "stir"):
                stick_name = state[1]
                plate_name = state[2]
                if stick_name in self.object_states_dict and plate_name in self.object_states_dict:
                    stick_state = self.object_states_dict[stick_name]
                    plate_state = self.object_states_dict[plate_name]
                    angle = stick_state.is_stirring_on(plate_state)
                    # print(f"angle_total:{self._stir_total_angle}")
                    # print(f"angle_last:{self._stir_last_angle}")
                    # print(f"angle_now:{angle}")
                    
                    if angle is not None:
                        if self._stir_last_angle is not None:
                            delta = angle - self._stir_last_angle
                            if delta > 3.14159:
                                delta -= 2 * 3.14159
                            elif delta < -3.14159:
                                delta += 2 * 3.14159
                            self._stir_total_angle += abs(delta)
                        self._stir_last_angle = angle
                    else:
                        self._stir_last_angle = None

            if len(state) == 2 and (state[0] == "Flip" or state[0] == "flip"):
                obj_name = state[1]
                if obj_name in self.object_states_dict:
                    obj_state = self.object_states_dict[obj_name]
                    # 第一帧记录初始姿态
                    if obj_name not in self._flip_initial_quats:
                        self._flip_initial_quats[obj_name] = np.array(
                            obj_state.get_geom_state()["quat"]
                        ).copy()
                    if obj_name not in self._flip_initial_height:
                        self._flip_initial_height[obj_name] = float(obj_state.get_geom_state()["pos"][2])

            if len(state) == 3 and state[0].lower() == "push":
                pusher_name = state[1]
                pushed_name = state[2]
                if (
                    pusher_name in self.object_states_dict
                    and pushed_name in self.object_states_dict
                ):
                    pusher_state = self.object_states_dict[pusher_name]
                    pushed_state = self.object_states_dict[pushed_name]

                    if pushed_name not in self._push_initial_pos:
                        self._push_initial_pos[pushed_name] = (
                            pushed_state.get_geom_state()["pos"][:2].copy()
                        )

                    if pusher_state.check_contact(pushed_state):
                        self._push_had_contact[(pusher_name, pushed_name)] = True
                        current_pos = pushed_state.get_geom_state()["pos"][:2]
                        disp = float(
                            np.linalg.norm(
                                current_pos - self._push_initial_pos[pushed_name]
                            )
                        )
                        self._push_max_displacement[pushed_name] = max(
                            self._push_max_displacement.get(pushed_name, 0.0), disp
                        )

        self.set_visualization()

    def _reset_internal(self):
        super()._reset_internal()
        self._wipe_covered_cells = set()
        self._stir_total_angle = 0.0
        self._stir_last_angle = None
        self._flip_initial_height = {}
        self._flip_initial_quats = {}
        self._push_initial_pos = {}
        self._push_max_displacement = {}
        self._push_had_contact = {}

    def set_visualization(self):

        for object_name in self.visualization_sites_list:
            for _, (site_name, site_visible) in (
                self.get_object(object_name).object_properties["vis_site_names"].items()
            ):
                vis_g_id = self.sim.model.site_name2id(site_name)
                if ((self.sim.model.site_rgba[vis_g_id][3] <= 0) and site_visible) or (
                    (self.sim.model.site_rgba[vis_g_id][3] > 0) and not site_visible
                ):
                    # We toggle the alpha value
                    self.sim.model.site_rgba[vis_g_id][3] = (
                        1 - self.sim.model.site_rgba[vis_g_id][3]
                    )

    def _setup_camera(self, mujoco_arena):
        mujoco_arena.set_camera(
            camera_name="agentview",
            pos=[0.6586131746834771, 0.0, 1.6103500240372423],
            quat=[
                0.6380177736282349,
                0.3048497438430786,
                0.30484986305236816,
                0.6380177736282349,
            ],
        )

        # For visualization purpose <camera mode="fixed" name="frontview" pos="1.0 0 1.45" quat="0.56 0.43 0.43 0.56"/>
        # sq
        mujoco_arena.set_camera(
            camera_name="frontview", pos=[1.0, 0.0, 1.45], quat=[0.56, 0.43, 0.43, 0.56]
        )
        mujoco_arena.set_camera(
            camera_name="galleryview",
            pos=[2.844547668904445, 2.1279684793440667, 3.128616846013882],
            quat=[
                0.42261379957199097,
                0.23374411463737488,
                0.41646939516067505,
                0.7702690958976746,
            ],
        )
        mujoco_arena.set_camera(
            camera_name="paperview",
            pos=[2.1, 0.535, 2.075],
            quat=[0.513, 0.353, 0.443, 0.645],
        )
        setup_robosplat_cameras(mujoco_arena)


def setup_robosplat_cameras(mujoco_arena):
    """Use the same evaluation camera poses in both kitchen environments."""
    mujoco_arena.set_camera(
        camera_name="robosplatview_1",
        pos=[0.287180, -0.02, 1.827902],
        quat=[0.6903457, 0.15304588, 0.14097464, 0.6929115],
    )
    mujoco_arena.set_camera(
        camera_name="robosplatview_2",
        pos=[-0.31, 0.75, 1.467902],
        quat=[0.17592311, 0.050445125, -0.4914509, -0.85145897],
    )
    mujoco_arena.set_camera(
        camera_name="robosplatview_3",
        pos=[0.8, 0, 1.35],
        quat=[0.579228, 0.4055798, 0.4055798, 0.579228],
    )
    mujoco_arena.set_camera(
        camera_name="robosplatview_4",
        pos=[0.00, 0.65, 1.3],
        quat=[5.164284e-17, 0.0, 0.5372995, 0.8433914],
    )
