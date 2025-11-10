import os
import sys
import torch
import pytest
from PIL import Image
import numpy as np

# Ensure project root is on sys.path for imports
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.data.data_augment import ResizeTransform, RandomFlipTransform

@pytest.fixture
def sample_data():
    """Provides a sample PIL image and a target dictionary for tests."""
    # Create a simple 100x200 image
    image = Image.new('RGB', (200, 100))
    # Create a single bounding box [xmin, ymin, xmax, ymax]
    boxes = torch.tensor([[20., 30., 60., 80.]]) # 40x50 box
    targets = {'boxes': boxes}
    return image, targets

def test_resize_letterbox(sample_data):
    """Tests ResizeTransform with letterboxing."""
    image, targets = sample_data
    # Target size where width is the limiting dimension
    target_size = (150, 150)
    
    transform = ResizeTransform(target_size=target_size, letterbox=True)
    resized_image, resized_targets = transform(image, targets)

    # 1. Check image dimensions
    assert resized_image.size == (150, 150)

    # 2. Check box dimensions
    # Original image: 200x100. Target: 150x150.
    # Scale will be min(150/200, 150/100) = min(0.75, 1.5) = 0.75
    # New size: (200*0.75, 100*0.75) = (150, 75)
    # Padding: pad_x = (150-150)//2 = 0, pad_y = (150-75)//2 = 37
    scale = 0.75
    pad_x = 0
    pad_y = 37
    
    original_box = targets['boxes'][0]
    expected_box_x1 = original_box[0] * scale + pad_x
    expected_box_y1 = original_box[1] * scale + pad_y
    expected_box_x2 = original_box[2] * scale + pad_x
    expected_box_y2 = original_box[3] * scale + pad_y

    resized_box = resized_targets['boxes'][0]
    
    assert torch.allclose(resized_box, torch.tensor([expected_box_x1, expected_box_y1, expected_box_x2, expected_box_y2]))

def test_resize_stretch(sample_data):
    """Tests ResizeTransform with simple stretching."""
    image, targets = sample_data
    target_size = (50, 100) # Half the original size (h, w)
    
    transform = ResizeTransform(target_size=target_size, letterbox=False)
    resized_image, resized_targets = transform(image, targets)

    # 1. Check image dimensions
    assert resized_image.size == (100, 50) # PIL size is (w, h)

    # 2. Check box dimensions
    # Original image: 200x100. Target: 100x50 (w,h).
    # scale_x = 100/200 = 0.5, scale_y = 50/100 = 0.5
    scale_x = 0.5
    scale_y = 0.5
    
    original_box = targets['boxes'][0]
    expected_box_x1 = original_box[0] * scale_x
    expected_box_y1 = original_box[1] * scale_y
    expected_box_x2 = original_box[2] * scale_x
    expected_box_y2 = original_box[3] * scale_y
    
    resized_box = resized_targets['boxes'][0]
    
    assert torch.allclose(resized_box, torch.tensor([expected_box_x1, expected_box_y1, expected_box_x2, expected_box_y2]))

def test_random_flip_horizontal(sample_data):
    """Tests RandomFlipTransform for horizontal flip."""
    image, targets = sample_data
    w, _ = image.size # w = 200
    
    # Force flip by setting p=1.0
    transform = RandomFlipTransform(p=1.0)
    flipped_image, flipped_targets = transform(image, targets)

    # 1. Check if image is flipped (a simple check)
    # A robust check is difficult without pixel manipulation, but we can check size
    assert image.size == flipped_image.size

    # 2. Check box dimensions
    # Original box: [20, 30, 60, 80]
    # Flipped box: x1' = w - x2, x2' = w - x1
    # x1' = 200 - 60 = 140
    # x2' = 200 - 20 = 180
    # y coords should be unchanged
    expected_box = torch.tensor([140., 30., 180., 80.])
    flipped_box = flipped_targets['boxes'][0]
    
    assert torch.allclose(flipped_box, expected_box)

def test_random_flip_no_flip(sample_data):
    """Tests that nothing happens when flip probability is 0."""
    image, targets = sample_data
    
    # Force no flip by setting p=0.0
    transform = RandomFlipTransform(p=0.0)
    not_flipped_image, not_flipped_targets = transform(image, targets)

    # Image and targets should be identical to the original
    # For PIL images, equality check is not as straightforward as tensor.
    # We can check if they are the same object or have same pixel data.
    assert id(image) == id(not_flipped_image)
    assert torch.equal(targets['boxes'], not_flipped_targets['boxes'])
