
import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import cv2
import numpy as np
from collections import namedtuple
from pathlib import Path
import torch.multiprocessing as mp
from datasets.utils import set_seed
import json

mp.set_start_method('spawn', force=True)
# Define custom classes
DatasetClass = namedtuple('DatasetClass', ['name', 'id', 'train_id', 'category', 'category_id', 'has_instances', 'ignore_in_eval', 'color'])

#Synthetic datasets - No Vegetation
custom_classes = [
    # DatasetClass('clutter', 0, 255, 'void', 0, False, True, (0, 0, 0)),
    DatasetClass('clutter', 0, 0, 'void', 0, False, False, (0, 0, 0)),      
    DatasetClass('building', 1, 1, 'void', 1, False, False, (196, 30, 8)),
    DatasetClass('road', 2, 2, 'void', 2, False, False, (102, 16, 239)),
    DatasetClass('tree', 3, 3, 'void', 3, False, False, (11, 236, 9)),
    DatasetClass('vegetation', 4, 255, 'void', 4, False, True, (153, 108, 6)), # Active for citypark, UAVid. Ignored(ignore_in_eval) for others( downtown, neighborhood, Village)
    DatasetClass('moving car', 5, 255, 'void', 5, False, True, (242, 107, 146)), # Ignored
    DatasetClass('vehicle', 6, 4, 'void', 5, False, False, (242, 107, 146)),
    DatasetClass('human', 7, 5, 'void', 6, False, False, (255, 255, 255))
]

#Synthetic datasets
# custom_classes = [
#     # DatasetClass('clutter', 0, 255, 'void', 0, False, True, (0, 0, 0)),
#     DatasetClass('clutter', 0, 0, 'void', 0, False, False, (0, 0, 0)),      
#     DatasetClass('building', 1, 1, 'void', 1, False, False, (196, 30, 8)),
#     DatasetClass('road', 2, 2, 'void', 2, False, False, (102, 16, 239)),
#     DatasetClass('tree', 3, 3, 'void', 3, False, False, (11, 236, 9)),
#     DatasetClass('vegetation', 4, 4, 'void', 4, False, False, (153, 108, 6)), # Active for citypark, Ignored for downtown
#     DatasetClass('moving car', 5, 255, 'void', 5, False, True, (242, 107, 146)), # Ignored
#     DatasetClass('vehicle', 6, 5, 'void', 5, False, False, (242, 107, 146)),
#     DatasetClass('human', 7, 6, 'void', 6, False, False, (255, 255, 255))
# ]

# Create a mapping from RGB to train_id
# Map RGB values to train IDs

rgb_to_train_id = {cls.color: cls.train_id for cls in custom_classes}

def create_train_id_to_color():
    """Creates mapping from train_id to RGB color for active classes."""
    max_train_id = max(cls.train_id for cls in custom_classes if not cls.ignore_in_eval)
    colors = []
    for train_id in range(max_train_id + 1):
        color = next((cls.color for cls in custom_classes 
                     if cls.train_id == train_id and not cls.ignore_in_eval), 
                    (0, 0, 0))
        colors.append(color)
    return np.array(colors)

train_id_to_color = create_train_id_to_color()
active_classes = [cls for cls in custom_classes if not cls.ignore_in_eval]

# Active class list
active_class_names = [cls.name for cls in active_classes]
active_ids = [cls.id for cls in active_classes]

class CustomDataset(Dataset):
    def __init__(self, synthetic_root=None, real_root=None, split='train', transform=None, use_ignore_index=True, seed=42):
        """
        Args:
            image_dir (str): Directory with input images.
            mask_dir (str): Directory with segmentation masks.
            transform (callable, optional): Transform to apply to images, masks.
        """
        if synthetic_root is None and real_root is None:
            raise ValueError("At least one of synthetic_root or real_root must be provided")

        self.synthetic_root = Path(synthetic_root) if synthetic_root else None
        self.real_root = Path(real_root) if real_root else None
        self.use_ignore_index = use_ignore_index
        self.custom_classes = custom_classes
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # self.root = Path(root).expanduser() 
        self.split = split
        self.transform = transform
        self.seed = seed
        set_seed(self.seed)
        # Load color mappings only if using real data
        if self.real_root is not None:
            config_path = Path(__file__).parent / "color_mappings.json"
            with open(config_path, 'r') as f:
                self.color_mappings = json.load(f)
            self.real_color_map = self._create_color_map("real", "synthetic")

        self._validate_setup()
        self.all_data = []
        self.random_shuffle_data()
        self.images, self.masks = self._gather_all_files()
        self.class_names = [cls.name for cls in self.custom_classes if not cls.ignore_in_eval]
        self.n_classes = len(self.class_names)
    
    def _create_color_map(self, source_dataset, target_dataset):
        """Create color mapping dictionary from source to target dataset"""
        source_colors = self.color_mappings[source_dataset]
        target_colors = self.color_mappings[target_dataset]
        
        return {
            tuple(source_colors[class_name]): tuple(target_colors[class_name])
            for class_name in source_colors.keys()
        }

    def random_shuffle_data(self):
        self.all_data = []
        set_seed(self.seed)
        # Synthetic data
        if self.synthetic_root:
            syn_split_dir = self.synthetic_root / self.split
            syn_images = sorted(list((syn_split_dir / "Images").glob('*.[pj][npj][gg]*')))
            syn_masks = sorted(list((syn_split_dir / "Labels").glob('*.png'))) if self.split != 'test' else [None] * len(syn_images)
            self.all_data.extend([(img, mask, False) for img, mask in zip(syn_images, syn_masks)])

        # Real data
        if self.real_root:
            real_split_dir = self.real_root / self.split
            for seq_dir in real_split_dir.iterdir():
                if seq_dir.is_dir():
                    real_images = sorted(list((seq_dir / "Images").glob('*.[pj][npj][gg]*')))  # Matches png, jpg, jpeg
                    real_masks = sorted(list((seq_dir / "Labels").glob('*.png'))) if self.split != 'test' else [None] * len(real_images)
                    self.all_data.extend([(img, mask, True) for img, mask in zip(real_images, real_masks)])

        np.random.shuffle(self.all_data)
    
    def convert_real_to_synthetic_colors(self, mask):
        converted_mask = np.zeros_like(mask)
        source_colors = self.color_mappings["real"]
        target_colors = self.color_mappings["synthetic"]
        for class_name in source_colors:
            real_color = tuple(source_colors[class_name])
            synthetic_color = tuple(target_colors[class_name])
            mask_idx = (mask == real_color).all(axis=-1)
            converted_mask[mask_idx] = synthetic_color
        return converted_mask

    def _validate_setup(self):
        if self.split not in ['train', 'val', 'test']:
            raise ValueError(f'Invalid split: {self.split}')

        # Validate synthetic data structure
        if self.synthetic_root is not None:
            self._validate_directory(self.synthetic_root / self.split, "synthetic")
        
        # Validate real data structure if provided
        if self.real_root is not None:
            self._validate_directory(self.real_root / self.split, "real")

    def _validate_directory(self, split_dir, dataset_type):
        simple_image_dir = split_dir / "Images"
        simple_mask_dir = split_dir / "Labels"

        if simple_image_dir.is_dir():
            if not simple_mask_dir.is_dir() and self.split in ['train', 'val']:
                raise ValueError(
                    f'Dataset not found or incomplete. The directory for masks "{simple_mask_dir}" '
                    f'is missing for {self.split} split in {dataset_type} dataset.'
                )
        else:
            valid_sequence = False
            for seq_dir in split_dir.iterdir():
                if not seq_dir.is_dir():
                    continue
                    
                image_dir = seq_dir / "Images"
                mask_dir = seq_dir / "Labels"
                
                if image_dir.is_dir():
                    valid_sequence = True
                    if not mask_dir.is_dir() and self.split in ['train', 'val']:
                        raise ValueError(
                            f'Dataset not found or incomplete. The mask directory "{mask_dir}" is missing '
                            f'for sequence "{seq_dir.name}" in {self.split} split of {dataset_type} dataset.'
                        )
            
            if not valid_sequence:
                raise ValueError(
                    f'Dataset not found or incomplete. No valid image directories found in "{split_dir}" '
                    f'for {dataset_type} dataset.'
                )

    def _gather_all_files(self):
        images, masks = [], []
        
        # Gather synthetic data
        if self.synthetic_root:
            syn_images, syn_masks = self._gather_files(self.synthetic_root)
            images.extend(syn_images)
            masks.extend(syn_masks)

        # Gather real data if provided
        if self.real_root:
            real_images, real_masks = self._gather_files(self.real_root)
            images.extend(real_images)
            masks.extend(real_masks)
        
        return images, masks

    def _gather_files(self,root):
        """
        Gather all image and mask file paths from the split directory.
        For test split, only gather images.
        """
        images = []
        masks = []
        split_dir = root / self.split
        # Check if the structure is simple (direct "Images" and "Labels" folders)
        simple_image_dir = os.path.join(split_dir, "Images")
        simple_mask_dir = os.path.join(split_dir, "Labels")

        if os.path.isdir(simple_image_dir):
            # Simple structure
            images += sorted([os.path.join(simple_image_dir, f) for f in os.listdir(simple_image_dir) 
                            if f.endswith(('.png', '.jpg', '.jpeg'))])
            if os.path.isdir(simple_mask_dir) and self.split != 'test':
                # Include masks only if directory exists and not in test mode
                masks += sorted([os.path.join(simple_mask_dir, f) for f in os.listdir(simple_mask_dir) 
                            if f.endswith(('.png'))])
        else:
            # Nested structure with sequences
            for seq_dir in sorted(os.listdir(split_dir)):
                seq_path = os.path.join(split_dir, seq_dir)
                if os.path.isdir(seq_path):
                    image_dir = os.path.join(seq_path, "Images")
                    mask_dir = os.path.join(seq_path, "Labels")
                    if os.path.isdir(image_dir):
                        images += sorted([os.path.join(image_dir, f) for f in os.listdir(image_dir) 
                                    if f.endswith(('.png', '.jpg', '.jpeg'))])
                    if os.path.isdir(mask_dir) and self.split != 'test':
                        masks += sorted([os.path.join(mask_dir, f) for f in os.listdir(mask_dir) 
                                    if f.endswith(('.png'))])

        # For test split, return empty mask list
        if self.split == 'test':
            masks = [None] * len(images)

        return images, masks

    def __len__(self):
        return len(self.images)
        # return self.images.size(0)

    def encode_target(self, mask_np):
        """
        Encodes the segmentation mask from RGB to train IDs.

        Args:
            mask_np (np.ndarray): An RGB mask with shape (H, W, 3).

        Returns:
            np.ndarray: Encoded mask with train IDs.
        """
        # mask_tensor = np.zeros(mask_np.shape[:2], dtype=np.uint8)  # Initialize with zeros
        mask_tensor = np.full(mask_np.shape[:2], 255, dtype=np.uint8)  # Initialize with ignore index
        # Map active classes and ignored classes
        for cls in self.custom_classes:
            train_id = cls.train_id
            mask_tensor[(mask_np == cls.color).all(axis=-1)] = train_id
        return mask_tensor

    def __getitem__(self, idx):
        img_path = str(self.images[idx])
        image = cv2.imread(img_path)
        if image is None:
            raise ValueError(f"Failed to load image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.split == 'test':
            if self.transform:
                transformed = self.transform(image=image)
                image = transformed['image']
            else:
                image = torch.from_numpy(image).permute(2, 0, 1).float()
            meta = {"path": img_path}
            return image, None, meta

        msk_path = str(self.masks[idx])
        mask = cv2.imread(msk_path)
        if mask is None:
            raise ValueError(f"Failed to load mask: {msk_path}")
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)

        if self.real_root is not None:
            mask = self.convert_real_to_synthetic_colors(mask)

        mask_tensor = self.encode_target(mask)

        if self.transform:
            transformed = self.transform(image=image, mask=mask_tensor)
            image = transformed['image']
            mask_tensor = transformed['mask'].long()

        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).permute(2, 0, 1).float()
        if isinstance(mask_tensor, np.ndarray):
            mask_tensor = torch.from_numpy(mask_tensor).long()

        # meta = {"path": img_path}
        return image, mask_tensor
    
