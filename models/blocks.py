"""  
Building blocks for Progressive GAN Cat Generator  
"""  
import tensorflow as tf  
from tensorflow.keras.layers import (  
    UpSampling2D, Conv2D, Dense, Reshape, LeakyReLU,   
    Activation, AveragePooling2D, Flatten  
)  
from layers.equalize_learning_rate import EqualizeLearningRate  
from layers.pixel_normalization import PixelNormalization  
from layers.minibatch_stddev import MinibatchSTDDEV  
  
# Kernel initializer configuration  
kernel_initializer = 'he_normal'  
output_activation = tf.keras.activations.tanh  
  
  
def upsample_block(x, filters1, filters2, kernel_size=3, strides=1,   
                   padding='valid', activation=tf.nn.leaky_relu, name=''):  
    """  
    Upsampling + 2 Convolution-Activation block for generator  
      
    Args:  
        x: Input tensor  
        filters1: Number of filters for first conv layer  
        filters2: Number of filters for second conv layer  
        kernel_size: Convolution kernel size  
        strides: Convolution strides  
        padding: Padding type  
        activation: Activation function  
        name: Block name prefix  
          
    Returns:  
        Tuple of (processed_tensor, upsampled_tensor)  
    """  
    upsample = UpSampling2D(size=2, interpolation='nearest')(x)  
    upsample_x = EqualizeLearningRate(  
        Conv2D(filters1, kernel_size, strides, padding=padding,  
               kernel_initializer=kernel_initializer, bias_initializer='zeros'),   
        name=name+'_conv2d_1')(upsample)  
    x = PixelNormalization()(upsample_x)  
    x = Activation(activation)(x)  
    x = EqualizeLearningRate(  
        Conv2D(filters2, kernel_size, strides, padding=padding,  
               kernel_initializer=kernel_initializer, bias_initializer='zeros'),   
        name=name+'_conv2d_2')(x)  
    x = PixelNormalization()(x)  
    x = Activation(activation)(x)  
    return x, upsample  
  
  
def downsample_block(x, filters1, filters2, kernel_size=3, strides=1,   
                     padding='valid', activation=tf.nn.leaky_relu, name=''):  
    """  
    2 Convolution-Activation + Downsampling block for discriminator  
      
    Args:  
        x: Input tensor  
        filters1: Number of filters for first conv layer  
        filters2: Number of filters for second conv layer  
        kernel_size: Convolution kernel size  
        strides: Convolution strides  
        padding: Padding type  
        activation: Activation function  
        name: Block name prefix  
          
    Returns:  
        Downsampled tensor  
    """  
    x = EqualizeLearningRate(  
        Conv2D(filters1, kernel_size, strides, padding=padding,  
               kernel_initializer=kernel_initializer, bias_initializer='zeros'),   
        name=name+'_conv2d_1')(x)  
    x = Activation(activation)(x)  
    x = EqualizeLearningRate(  
        Conv2D(filters2, kernel_size, strides, padding=padding,  
               kernel_initializer=kernel_initializer, bias_initializer='zeros'),   
        name=name+'_conv2d_2')(x)  
    x = Activation(activation)(x)  
    downsample = AveragePooling2D(pool_size=2)(x)  
    return downsample  
  
  
def generator_input_block(x):  
    """  
    Generator input block - converts noise vector to initial feature maps  
      
    Args:  
        x: Input noise tensor  
          
    Returns:  
        Initial 4x4 feature maps  
    """  
    x = EqualizeLearningRate(  
        Dense(4*4*512, kernel_initializer=kernel_initializer, bias_initializer='zeros'),   
        name='g_input_dense')(x)  
    x = PixelNormalization()(x)  
    x = LeakyReLU()(x)  
    x = Reshape((4, 4, 512))(x)  
    x = EqualizeLearningRate(  
        Conv2D(512, 3, strides=1, padding='same',  
               kernel_initializer=kernel_initializer, bias_initializer='zeros'),   
        name='g_input_conv2d')(x)  
    x = PixelNormalization()(x)  
    x = LeakyReLU()(x)  
    return x  
  
  
def discriminator_block(x):  
    """  
    Discriminator output block - final processing before classification  
      
    Args:  
        x: Input feature tensor  
          
    Returns:  
        Classification logits  
    """  
    x = MinibatchSTDDEV()(x)  
    x = EqualizeLearningRate(  
        Conv2D(512, 3, strides=1, padding='same',  
               kernel_initializer=kernel_initializer, bias_initializer='zeros'),   
        name='d_output_conv2d_1')(x)  
    x = LeakyReLU()(x)  
    x = EqualizeLearningRate(  
        Conv2D(512, 4, strides=1, padding='valid',  
               kernel_initializer=kernel_initializer, bias_initializer='zeros'),   
        name='d_output_conv2d_2')(x)  
    x = LeakyReLU()(x)  
    x = Flatten()(x)  
    x = EqualizeLearningRate(  
        Dense(1, kernel_initializer=kernel_initializer, bias_initializer='zeros'),   
        name='d_output_dense')(x)  
    return x