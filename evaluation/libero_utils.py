"""Utils for evaluating policies in LIBERO simulation environments."""

import math
import os
import numpy as np
# This requires to download LIBERO repo
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv, OffScreenRenderEnv_for_Robosplat
from moviepy.video.io.ImageSequenceClip import ImageSequenceClip
import cv2
def apply_low_res_filter(image, scale_factor=0.5):
    """
    输入: image (H, W, C)
    scale_factor: 缩放比例。
                  0.5 表示缩小一半再放大（比较温和）。
                  0.25 表示缩小到 1/4 再放大（非常模糊，像高度压缩的 Splat）。
    """
    h, w = image.shape[:2]
    
    # 1. 缩小 (Downsample)
    # 使用 INTER_LINEAR 或 INTER_NEAREST 都可以，INTER_AREA 也可以
    small_img = cv2.resize(image, (int(w * scale_factor), int(h * scale_factor)), 
                           interpolation=cv2.INTER_LINEAR)
    
    # 2. 放大回原尺寸 (Upsample)
    # 必须使用 INTER_LINEAR (双线性插值) 或 INTER_CUBIC，这样才能产生“糊”的感觉
    restored_img = cv2.resize(small_img, (w, h), 
                              interpolation=cv2.INTER_LINEAR)
    
    return restored_img


def get_episode_length(task_suite_name="libero_dig_seen") -> int:
    if task_suite_name not in {"libero_dig_seen", "libero_dig_unseen"}:
        raise ValueError(f"Unknown HIT-Bench suite: {task_suite_name}")
    return 420


def get_libero_env(task, resolution=256):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
    )
    env_args = {
        "bddl_file_name": task_bddl_file,
        "camera_heights": resolution,
        "camera_widths": resolution,
        "controller":"JOINT_POSITION",
        "camera_names":["robot0_eye_in_hand", "frontview"],
        "arena_type":"table",
    }
    env = OffScreenRenderEnv(**env_args)
    env.seed(
        0
    )  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description

def get_robosplat_env(task):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
    )
    env_args = {
        "bddl_file_name": task_bddl_file,
        "camera_heights": 720,
        "camera_widths": 1280,
        "controller":"JOINT_POSITION",
        "camera_names":["robot0_eye_in_hand", "robosplatview_1", "robosplatview_2", "frontview"],
        # "table_full_size":(0.79,1.49,0.05),
        "table_full_size":(0.92,1.62,0.05),
        "arena_type":"table",
    }
    env = OffScreenRenderEnv_for_Robosplat(**env_args)
    env.seed(
        0
    )  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description

def get_robosplat_env_512(task):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
    )
    env_args = {
        "bddl_file_name": task_bddl_file,
        "camera_heights": 512,
        "camera_widths": 512,
        "controller":"JOINT_POSITION",
        "camera_names":["robot0_eye_in_hand", "robosplatview_3", "robosplatview_4", "frontview"],
        # "table_full_size":(0.79,1.49,0.05),
        "table_full_size":(0.8,1.5,0.05),
        "arena_type":"table",
    }
    env = OffScreenRenderEnv_for_Robosplat(**env_args)
    env.seed(
        0
    )  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description

def get_robosplat_env_256(task):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
    )
    env_args = {
        "bddl_file_name": task_bddl_file,
        "camera_heights": 256,
        "camera_widths": 256,
        "controller":"JOINT_POSITION",
        "camera_names":["robot0_eye_in_hand", "robosplatview_3", "robosplatview_4", "frontview"],
        # "table_full_size":(0.79,1.49,0.05),
        "table_full_size":(0.8,1.5,0.05),
        "arena_type":"table",
    }
    env = OffScreenRenderEnv_for_Robosplat(**env_args)
    env.seed(
        0
    )  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description

def get_libero_dummy_action():
    """Get dummy/no-op action, used to roll out the simulation while the robot does nothing."""
    return [0, 0, 0, 0, 0, 0, -1]


def resize_image(img, resize_size):
    """
    Takes numpy array corresponding to a single image and returns resized image as numpy array.

    NOTE (Moo Jin): To make input images in distribution with respect to the inputs seen at training time, we follow
                    the same resizing scheme used in the Octo dataloader, which OpenVLA uses for training.
    """
    # Only the legacy Octo resizing helper uses TensorFlow. DIG does not call it.
    import tensorflow as tf

    assert isinstance(resize_size, tuple)
    # Resize to image size expected by model
    img = tf.image.encode_jpeg(img)  # Encode as JPEG, as done in RLDS dataset builder
    img = tf.io.decode_image(
        img, expand_animations=False, dtype=tf.uint8
    )  # Immediately decode back
    img = tf.image.resize(img, resize_size, method="lanczos3", antialias=True)
    img = tf.cast(tf.clip_by_value(tf.round(img), 0, 255), tf.uint8)
    img = img.numpy()
    return img


def get_libero_image(obs):
    """Extracts third-person image from observations and preprocesses it."""
    front_image = obs["frontview_image"][::-1].copy()
    # img = img[::-1, ::-1]  # IMPORTANT: rotate 180 degrees to match train preprocessing
    return front_image


def get_libero_wrist_image(obs):
    """Extracts wrist camera image from observations and preprocesses it."""
    wrist_image = obs["robot0_eye_in_hand_image"][::-1].copy()
    # img = img[::-1, ::-1]  # IMPORTANT: rotate 180 degrees to match train preprocessing
    return wrist_image

def get_libero_side_image(obs):
    """Extracts wrist camera image from observations and preprocesses it."""
    img = obs["side_image"]
    # img = img[::-1, ::-1]  # IMPORTANT: rotate 180 degrees to match train preprocessing
    img = img[::-1]
    return img

def get_libero_robosuite_image_1(obs):
    """Extracts wrist camera image from observations and preprocesses it."""
    img = obs["robosplatview_1_image"]
    # img = img[::-1, ::-1]  # IMPORTANT: rotate 180 degrees to match train preprocessing
    img = img[::-1]
    # img = apply_low_res_filter(img, scale_factor=0.4)
    return img

def get_libero_robosuite_image_2(obs):
    """Extracts wrist camera image from observations and preprocesses it."""
    img = obs["robosplatview_2_image"]
    # img = img[::-1, ::-1]  # IMPORTANT: rotate 180 degrees to match train preprocessing
    img = img[::-1]
    # img = apply_low_res_filter(img, scale_factor=0.4)
    return img

def get_libero_robosuite_image_3(obs):
    """Extracts wrist camera image from observations and preprocesses it."""
    img = obs["robosplatview_3_image"]
    # img = img[::-1, ::-1]  # IMPORTANT: rotate 180 degrees to match train preprocessing
    img = img[::-1]
    # img = apply_low_res_filter(img, scale_factor=0.4)
    return img

def get_libero_robosuite_image_4(obs):
    """Extracts wrist camera image from observations and preprocesses it."""
    img = obs["robosplatview_4_image"]
    # img = img[::-1, ::-1]  # IMPORTANT: rotate 180 degrees to match train preprocessing
    img = img[::-1]
    # img = apply_low_res_filter(img, scale_factor=0.4)
    return img

def save_rollout_gif(img_list, path, fps=15):
    clip = ImageSequenceClip(img_list, fps=fps)
    clip.write_gif(path, fps=fps)

def save_rollout_video(img_list, path, fps=15):
    """将图像列表保存为 mp4 视频"""
    # 创建视频剪辑
    clip = ImageSequenceClip(img_list, fps=fps)
    
    # 将 write_gif 改为 write_videofile
    # codec="libx264" 是 H.264 编码，兼容性最好
    # audio=False 因为仿真通常没有声音
    # logger=None 减少控制台输出，加快保存速度
    clip.write_videofile(path, fps=fps, codec="libx264", audio=False, logger=None)

def quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55

    Converts quaternion to axis-angle format.
    Returns a unit vector direction scaled by its angle in radians.

    Args:
        quat (np.array): (x,y,z,w) vec4 float angles

    Returns:
        np.array: (ax,ay,az) axis-angle exponential coordinates
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den
