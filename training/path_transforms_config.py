"""The released robosuite_0726 index uses local paths directly."""
PATH_TRANSFORMS = {}


def get_path_transforms(dataset_name):
    return PATH_TRANSFORMS.get(dataset_name, {})
