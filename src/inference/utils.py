import cv2
import torch
import numpy as np

def preprocess_image(image_path, input_size):
    """加载图像，进行letterbox缩放，归一化，并转换为Tensor"""
    original_img = cv2.imread(image_path)
    h, w, _ = original_img.shape
    
    # Letterbox
    scale = min(input_size[0] / h, input_size[1] / w)
    resized_h, resized_w = int(h * scale), int(w * scale)
    resized_img = cv2.resize(original_img, (resized_w, resized_h))
    
    padded_img = np.full((input_size[0], input_size[1], 3), 114, dtype=np.uint8)
    padded_img[(input_size[0] - resized_h) // 2 : (input_size[0] - resized_h) // 2 + resized_h,
               (input_size[1] - resized_w) // 2 : (input_size[1] - resized_w) // 2 + resized_w, :] = resized_img
    
    # BGR to RGB, HWC to CHW, Normalize
    padded_img = padded_img[:, :, ::-1]
    padded_img = np.ascontiguousarray(padded_img.transpose(2, 0, 1))
    padded_img = torch.from_numpy(padded_img).float() / 255.0
    
    # Add batch dimension
    padded_img = padded_img.unsqueeze(0)
    
    return original_img, padded_img

