"""  
Minibatch Standard Deviation layer for Progressive GAN Cat Generator  
"""  
import tensorflow as tf  
  
  
class MinibatchSTDDEV(tf.keras.layers.Layer):  
    """  
    Reference from official PGGAN implementation  
    https://github.com/tkarras/progressive_growing_of_gans/blob/master/networks.py  
      
    This layer computes the standard deviation across the minibatch and appends  
    it as an additional feature map. This helps improve diversity in generated samples  
    by providing the discriminator with information about batch statistics.  
      
    Arguments:  
        group_size: An integer number, minibatch must be divisible by   
                   (or smaller than) group_size. Default is 4.  
    """  
      
    def __init__(self, group_size=4, **kwargs):  
        super(MinibatchSTDDEV, self).__init__(**kwargs)  
        self.group_size = group_size  
  
    def call(self, inputs):  
        """  
        Forward pass of MinibatchSTDDEV layer  
          
        Args:  
            inputs: Input tensor of shape [N, H, W, C]  
              
        Returns:  
            Output tensor of shape [N, H, W, C+1] with stddev feature appended  
        """  
        # Minibatch must be divisible by (or smaller than) group_size  
        group_size = tf.minimum(self.group_size, tf.shape(inputs)[0])  
        s = inputs.shape  # [NHWC] Input shape  
          
        # [GMHWC] Split minibatch into M groups of size G  
        y = tf.reshape(inputs, [group_size, -1, s[1], s[2], s[3]])  
        y = tf.cast(y, tf.float32)  # [GMHWC] Cast to FP32  
          
        # [GMHWC] Subtract mean over group  
        y -= tf.reduce_mean(y, axis=0, keepdims=True)  
          
        # [MHWC] Calculate variance over group  
        y = tf.reduce_mean(tf.square(y), axis=0)  
          
        # [MHWC] Calculate stddev over group  
        y = tf.sqrt(y + 1e-8)  
          
        # [M111] Take average over feature maps and pixels  
        y = tf.reduce_mean(y, axis=[1, 2, 3], keepdims=True)  
          
        # [M111] Cast back to original data type  
        y = tf.cast(y, inputs.dtype)  
          
        # [NHW1] Replicate over group and pixels  
        y = tf.tile(y, [group_size, s[1], s[2], 1])  
          
        # [NHWC] Append as new feature map  
        return tf.concat([inputs, y], axis=-1)  
      
    def compute_output_shape(self, input_shape):  
        """  
        Compute output shape - adds one channel to input  
          
        Args:  
            input_shape: Shape tuple of input  
              
        Returns:  
            Output shape tuple with one additional channel  
        """  
        return (input_shape[0], input_shape[1], input_shape[2], input_shape[3] + 1)  
      
    def get_config(self):  
        """Return layer configuration for serialization"""  
        config = super(MinibatchSTDDEV, self).get_config()  
        config.update({'group_size': self.group_size})  
        return config