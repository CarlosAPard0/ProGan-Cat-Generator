"""  
Dataset loading and configuration for Progressive GAN Cat Generator  
"""  
import os  
import tensorflow as tf  
from config.settings import get_dataset_path, AUTOTUNE, calculate_batch_size  
from data.preprocessing import create_preprocess_function  
  
  
class ProgressiveDataset:  
    """  
    Dataset manager for progressive training with different resolutions  
    """  
      
    def __init__(self, image_size, batch_size=None, shuffle_buffer=100):  
        """  
        Initialize dataset for specific resolution  
          
        Args:  
            image_size: Target image resolution  
            batch_size: Batch size (auto-calculated if None)  
            shuffle_buffer: Buffer size for shuffling  
        """  
        self.image_size = image_size  
        self.batch_size = batch_size or calculate_batch_size(image_size)  
        self.shuffle_buffer = shuffle_buffer  
        self.dataset_path = get_dataset_path(image_size)  
          
    def get_dataset_size(self):  
        """  
        Get total number of images in dataset  
          
        Returns:  
            Number of images in dataset  
        """  
        return len(os.listdir(self.dataset_path))  
      
    def create_dataset(self):  
        """  
        Create TensorFlow dataset for training  
          
        Returns:  
            Configured tf.data.Dataset  
        """  
        # List all image files  
        list_ds = tf.data.Dataset.list_files(self.dataset_path + '/*')  
          
        # Create preprocessing function for current resolution  
        preprocess_function = create_preprocess_function(self.image_size)  
          
        # Apply preprocessing, shuffle, and batch  
        dataset = (list_ds  
                  .map(preprocess_function, num_parallel_calls=AUTOTUNE)  
                  .shuffle(self.shuffle_buffer)  
                  .batch(self.batch_size)  
                  .prefetch(AUTOTUNE))  
          
        return dataset  
      
    def get_sample_batch(self):  
        """  
        Get a sample batch for visualization  
          
        Returns:  
            Sample batch tensor  
        """  
        dataset = self.create_dataset()  
        return next(iter(dataset))  
  
  
def create_progressive_dataset(image_size, batch_size=None):  
    """  
    Factory function to create dataset for specific resolution  
      
    Args:  
        image_size: Target image resolution  
        batch_size: Batch size (auto-calculated if None)  
          
    Returns:  
        ProgressiveDataset instance  
    """  
    return ProgressiveDataset(image_size, batch_size)  
  
  
def get_training_steps(image_size, batch_size=None):  
    """  
    Calculate number of training steps per epoch  
      
    Args:  
        image_size: Target image resolution  
        batch_size: Batch size (auto-calculated if None)  
          
    Returns:  
        Number of training steps per epoch  
    """  
    if batch_size is None:  
        batch_size = calculate_batch_size(image_size)  
      
    dataset_path = get_dataset_path(image_size)  
    total_images = len(os.listdir(dataset_path))  
      
    return math.ceil(total_images / batch_size)