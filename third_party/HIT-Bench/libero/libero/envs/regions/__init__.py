from .base_region_sampler import *
from .workspace_region_sampler import *
from .object_property_sampler import *

REGION_SAMPLERS = {
    "libero_kitchen_tabletop_manipulation": {
        "kitchen_table": Libero100TableRegionSampler,
    },
}


def get_region_samplers(problem_name, region_sampler_name):
    return REGION_SAMPLERS[problem_name][region_sampler_name]
