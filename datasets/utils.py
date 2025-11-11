
import os
import torch
import random
import numpy as np

def set_seed(seed):
    """
    Set all random seeds and CUDA configurations for reproducibility.
    
    Args:
        seed (int): Seed value to use for all random number generators
    """
    # Python random
    random.seed(seed)
    
    # Numpy
    np.random.seed(seed)
    
    # PyTorch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # for multi-GPU
        
        # These settings ensure deterministic GPU operations
        torch.backends.cudnn.deterministic = True  
        torch.backends.cudnn.benchmark = False
        
    # Set Python hash seed
    os.environ['PYTHONHASHSEED'] = str(seed)

#----------------- not using in the main ---------------------
def verify_unet_weights(model):
    first_conv = model.encoder.conv1.weight.data
    mean_val = first_conv.mean()
    std_val = first_conv.std()
    print(f"UNet first conv layer - Mean: {mean_val:.6f}, Std: {std_val:.6f}")

def verify_segformer_weights(model):
    # Check first patch embedding weights
    patch_embed = model.segformer.encoder.patch_embeddings[0].proj.weight
    print(f"First patch embedding - Mean: {patch_embed.mean():.6f}, Std: {patch_embed.std():.6f}")
    # Check first attention layer weights
    attention = model.segformer.encoder.block[0][0].attention.self.query.weight
    print(f"First attention layer - Mean: {attention.mean():.6f}, Std: {attention.std():.6f}")

def calculate_memory_requirements(model, image_size=(512, 512), batch_size=1, num_images=1000):
   # Model parameters memory
   param_size = sum(p.nelement() * p.element_size() for p in model.parameters())
   
   # Single image memory (input + features + gradients)
   h, w = image_size
   single_image = h * w * 3 * 4  # Height * Width * Channels * bytes_per_float
   memory_per_image = single_image * 3  # Forward pass + backward pass + gradients
   
   # Batch memory
   batch_memory = memory_per_image * batch_size
   
   # Total memory for one iteration
   total_memory = param_size + batch_memory
   
   # Convert to GB
   total_gb = total_memory / (1024**3)
   
   return total_gb

def suggest_batch_size(model, available_gpu_memory=80):
   # Test different batch sizes
   for batch_size in [32, 16, 8, 4, 2, 1]:
       memory_needed = calculate_memory_requirements(model, batch_size=batch_size)
       if memory_needed < available_gpu_memory * 0.8:  # Keep 20% buffer
           return batch_size, memory_needed
   return 1, memory_needed  # Fallback to batch_size=1

def print_available_memory():
    if torch.cuda.is_available():
        print("GPU Memory Summary:")
        print(torch.cuda.memory_summary())
        print(f"\nTotal Memory: {torch.cuda.get_device_properties(0).total_memory/1e9:.2f} GB")
        print(f"Reserved: {torch.cuda.memory_reserved()/1e9:.2f} GB")
        print(f"Allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB")
        print(f"Free: {(torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated())/1e9:.2f} GB")