"""  
Loss functions for Progressive GAN Cat Generator  
"""  
import tensorflow as tf  
from config.settings import LAMBDA, NOISE_DIM  
  
  
@tf.function  
def wgan_gp_discriminator_loss(generator, discriminator, real_images, alpha, batch_size):  
    """  
    WGAN-GP discriminator loss with gradient penalty  
      
    Args:  
        generator: Generator model  
        discriminator: Discriminator model  
        real_images: Batch of real images  
        alpha: Alpha value for progressive training  
        batch_size: Current batch size  
          
    Returns:  
        Discriminator loss tensor  
    """  
    noise = tf.random.normal([batch_size, NOISE_DIM])  
    epsilon = tf.random.uniform(shape=[batch_size, 1, 1, 1], minval=0, maxval=1)  
      
    with tf.GradientTape(persistent=True) as d_tape:  
        with tf.GradientTape() as gp_tape:  
            fake_images = generator([noise, alpha], training=True)  
            fake_images_mixed = epsilon * tf.dtypes.cast(real_images, tf.float32) + ((1 - epsilon) * fake_images)  
            fake_mixed_pred = discriminator([fake_images_mixed, alpha], training=True)  
              
        # Compute gradient penalty  
        grads = gp_tape.gradient(fake_mixed_pred, fake_images_mixed)  
        grad_norms = tf.sqrt(tf.reduce_sum(tf.square(grads), axis=[1, 2, 3]))  
        gradient_penalty = tf.reduce_mean(tf.square(grad_norms - 1))  
          
        fake_pred = discriminator([fake_images, alpha], training=True)  
        real_pred = discriminator([real_images, alpha], training=True)  
          
        d_loss = tf.reduce_mean(fake_pred) - tf.reduce_mean(real_pred) + LAMBDA * gradient_penalty  
      
    return d_loss  
  
  
@tf.function  
def wgan_gp_generator_loss(generator, discriminator, alpha, batch_size):  
    """  
    WGAN-GP generator loss  
      
    Args:  
        generator: Generator model  
        discriminator: Discriminator model  
        alpha: Alpha value for progressive training  
        batch_size: Current batch size  
          
    Returns:  
        Generator loss tensor  
    """  
    noise = tf.random.normal([batch_size, NOISE_DIM])  
      
    with tf.GradientTape() as g_tape:  
        fake_images = generator([noise, alpha], training=True)  
        fake_pred = discriminator([fake_images, alpha], training=True)  
        g_loss = -tf.reduce_mean(fake_pred)  
      
    return g_loss