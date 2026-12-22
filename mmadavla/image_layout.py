from PIL import Image


def merge_multiview_rgb(third_rgb, gripper_rgb=None, rgb_size=256):
    third_rgb = Image.fromarray(third_rgb)
    if gripper_rgb is not None:
        gripper_rgb = Image.fromarray(gripper_rgb)
    third_rgb = third_rgb.resize((rgb_size, rgb_size // 2), Image.LANCZOS)
    if gripper_rgb is not None:
        gripper_rgb = gripper_rgb.resize((rgb_size, rgb_size // 2), Image.LANCZOS)
    rgb = Image.new('RGB', (rgb_size, rgb_size))
    rgb.paste(third_rgb, (0, 0))
    if gripper_rgb is not None:
        rgb.paste(gripper_rgb, (0, rgb_size // 2))
    return rgb
