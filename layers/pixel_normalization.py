"""  
Pixel Normalization layer for Progressive GAN Cat Generator  
"""  
import tensorflow as tf  
  
  
class PixelNormalization(tf.keras.layers.Layer):  
    """  
    Pixel-wise feature vector normalization layer.  
      
    This layer normalizes the feature vector in each pixel to unit length.  
    It's used in Progressive GANs to prevent the escalation of signal magnitudes  
    as a result of competition between the generator and discriminator.  
      
    The normalization is applied across the channel dimension for each pixel,  
    helping to stabilize training and improve convergence.  
      
    Arguments:  
        epsilon: A small float added to the variance to avoid dividing by zero.  
                Default is 1e-8.  
    """  
      
    def __init__(self, epsilon=1e-8, **kwargs):  
        super(PixelNormalization, self).__init__(**kwargs)  
        self.epsilon = epsilon  
  
    def call(self, inputs):  
        """  
        Apply pixel normalization to input tensor  
          
        Args:  
            inputs: Input tensor of shape [N, H, W, C]  
              
        Returns:  
            Normalized tensor of same shape as input  
        """  
        # Calculate the L2 norm across the channel dimension (axis=-1)  
        # and normalize each pixel's feature vector to unit length  
        return inputs / tf.sqrt(tf.reduce_mean(tf.square(inputs), axis=-1, keepdims=True) + self.epsilon)  
      
    def compute_output_shape(self, input_shape):  
        """  
        Compute output shape - same as input shape  
          
        Args:  
            input_shape: Shape tuple of input  
              
        Returns:  
            Output shape tuple (same as input)  
        """  
        return input_shape  
      
    def get_config(self):  
        """Return layer configuration for serialization"""  
        config = super(PixelNormalization, self).get_config()  
        config.update({'epsilon': self.epsilon})  
        return config