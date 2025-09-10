"""  
Image preprocessing functions for Progressive GAN Cat Generator  
"""  
import tensorflow as tf  
from functools import partial  
  
  
def normalize(image):  
    """  
    Normalize images to [-1, 1] range  
      
    Args:  
        image: Input image tensor  
          
    Returns:  
        Normalized image tensor  
    """  
    image = tf.cast(image, tf.float32)  
    image = (image - 127.5) / 127.5  
    return image  
  
  
def augmentation(image):  
    """  
    Perform data augmentation on images  
      
    Args:  
        image: Input image tensor  
          
    Returns:  
        Augmented image tensor  
    """  
    image = tf.image.random_flip_left_right(image)  
    return image  
  
  
def preprocess_image(file_path, target_size=512):  
    """  
    Complete image preprocessing pipeline  
      
    Args:  
        file_path: Path to image file  
        target_size: Target resolution for resizing  
          
    Returns:  
        Preprocessed image tensor  
    """  
    # Read and decode image  
    images = tf.io.read_file(file_path)  
    images = tf.image.decode_jpeg(images, channels=3)  
      
    # Resize to target resolution  
    images = tf.image.resize(images, (target_size, target_size),  
                           method='nearest', antialias=True)  
      
    # Apply augmentation and normalization  
    images = augmentation(images)  
    images = normalize(images)  
      
    return images  
  
  
def create_preprocess_function(target_size):  
    """  
    Create a preprocessing function with fixed target size  
      
    Args:  
        target_size: Target image resolution  
          
    Returns:  
        Partial function for preprocessing  
    """  
    return partial(preprocess_image, target_size=target_size)