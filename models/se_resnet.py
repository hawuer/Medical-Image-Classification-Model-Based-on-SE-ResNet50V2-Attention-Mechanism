import time
import numpy as np
import tensorflow as tf
from keras import layers, models
from tensorflow.keras.layers import (Input, Add, Dense, Activation, ZeroPadding2D, 
                                     BatchNormalization, Flatten, Conv2D, 
                                     AveragePooling2D, MaxPooling2D, GlobalAveragePooling2D, GlobalMaxPooling2D)
from tensorflow.keras.models import Model
from tensorflow.keras.initializers import glorot_uniform

# ==========================================
# 1. 核心注意力模块 (SE Block)
# ==========================================
def se_block(input_tensor, reduction_ratio=16):
    """Squeeze-and-Excitation 模块"""
    num_channels = input_tensor.shape[-1]
    se = GlobalAveragePooling2D()(input_tensor) # Squeeze
    se = Dense(num_channels // reduction_ratio, activation='relu')(se) # Excitation
    se = Dense(num_channels, activation='sigmoid')(se)
    return layers.multiply([input_tensor, se]) # Scale

# ==========================================
# 2. ResNet50 (V1) 组件
# ==========================================
def identity_block(X, f, filters, stage, block):
    conv_name_base = "res" + str(stage) + block + "_branch"
    bn_name_base = "bn" + str(stage) + block + "_branch"
    F1, F2, F3 = filters
    X_shortcut = X

    X = Conv2D(filters=F1, kernel_size=(1, 1), strides=(1, 1), padding="valid", 
               name=conv_name_base + "2a", kernel_initializer=glorot_uniform(seed=0))(X)
    X = BatchNormalization(axis=3, name=bn_name_base + "2a")(X)
    X = Activation("relu")(X)

    X = Conv2D(filters=F2, kernel_size=(f, f), strides=(1, 1), padding="same", 
               name=conv_name_base + "2b", kernel_initializer=glorot_uniform(seed=0))(X)
    X = BatchNormalization(axis=3, name=bn_name_base + "2b")(X)
    X = Activation("relu")(X)

    X = Conv2D(filters=F3, kernel_size=(1, 1), strides=(1, 1), padding="valid", 
               name=conv_name_base + "2c", kernel_initializer=glorot_uniform(seed=0))(X)
    X = BatchNormalization(axis=3, name=bn_name_base + "2c")(X)

    X = se_block(X) 
    X = Add()([X, X_shortcut])
    X = Activation("relu")(X)
    return X

def convolutional_block(X, f, filters, stage, block, s=2):
    conv_name_base = 'res' + str(stage) + block + '_branch'
    bn_name_base = 'bn' + str(stage) + block + '_branch'
    F1, F2, F3 = filters
    X_shortcut = X

    X = Conv2D(F1, (1, 1), strides=(s, s), name=conv_name_base + '2a', padding='valid', kernel_initializer=glorot_uniform(seed=0))(X)
    X = BatchNormalization(axis=3, name=bn_name_base + '2a')(X)
    X = Activation('relu')(X)

    X = Conv2D(F2, (f, f), strides=(1, 1), name=conv_name_base + '2b', padding='same', kernel_initializer=glorot_uniform(seed=0))(X)
    X = BatchNormalization(axis=3, name=bn_name_base + '2b')(X)
    X = Activation('relu')(X)

    X = Conv2D(F3, (1, 1), strides=(1, 1), name=conv_name_base + '2c', padding='valid', kernel_initializer=glorot_uniform(seed=0))(X)
    X = BatchNormalization(axis=3, name=bn_name_base + '2c')(X)

    X_shortcut = Conv2D(F3, (1, 1), strides=(s, s), name=conv_name_base + '1', padding='valid', kernel_initializer=glorot_uniform(seed=0))(X_shortcut)
    X_shortcut = BatchNormalization(axis=3, name=bn_name_base + '1')(X_shortcut)

    X = layers.add([X, X_shortcut])
    X = Activation('relu')(X)
    return X

# ==========================================
# 3. ResNet50V2 组件
# ==========================================
def block2(x, filters, kernel_size=3, stride=1, conv_shortcut=False, name=None):
    preact = BatchNormalization(name=name + '_preact_bn')(x)
    preact = Activation('relu', name=name + '_preact_relu')(preact)
    if conv_shortcut:
        shortcut = Conv2D(4 * filters, 1, strides=stride, name=name + '_0_conv')(preact)
    else:
        shortcut = MaxPooling2D(1, strides=stride)(x) if stride > 1 else x

    x = Conv2D(filters, 1, strides=1, use_bias=False, name=name + '_1_conv')(preact)
    x = BatchNormalization(name=name + '_1_bn')(x)
    x = Activation('relu', name=name + '_1_relu')(x)
    x = ZeroPadding2D(padding=((1, 1), (1, 1)), name=name + '_2_pad')(x)
    x = Conv2D(filters, kernel_size, strides=stride, use_bias=False, name=name + '_2_conv')(x)
    x = BatchNormalization(name=name + '_2_bn')(x)
    x = Activation('relu', name=name + '_2_relu')(x)
    x = Conv2D(4 * filters, 1, name=name + '_3_conv')(x)
    x = se_block(x) 
    x = Add(name=name + '_out')([shortcut, x])
    return x

def stack2(x, filters, blocks, stride1=2, name=None):
    x = block2(x, filters, conv_shortcut=True, name=name + '_block1')
    for i in range(2, blocks):
        x = block2(x, filters, name=name + '_block' + str(i))
    x = block2(x, filters, stride=stride1, name=name + '_block' + str(blocks))
    return x

# ==========================================
# 4. 模型构造函数
# ==========================================
def ResNet50_SE(input_shape=(64, 64, 3), classes=6):
    X_input = Input(input_shape)
    X = ZeroPadding2D((3, 3))(X_input)
    X = Conv2D(64, (7, 7), strides=(2, 2), name="conv", kernel_initializer=glorot_uniform(seed=0))(X)
    X = BatchNormalization(axis=3, name="bn_conv1")(X)
    X = Activation("relu")(X)
    X = MaxPooling2D((3, 3), strides=(2, 2))(X)
    X = convolutional_block(X, f=3, filters=[64, 64, 256], stage=2, block="a", s=1)
    X = identity_block(X, f=3, filters=[64, 64, 256], stage=2, block="b")
    X = identity_block(X, f=3, filters=[64, 64, 256], stage=2, block="c")
    X = convolutional_block(X, f=3, filters=[128, 128, 512], stage=3, block="a", s=2)
    for b in ["b", "c", "d"]: X = identity_block(X, f=3, filters=[128, 128, 512], stage=3, block=b)
    X = convolutional_block(X, f=3, filters=[256, 256, 1024], stage=4, block="a", s=2)
    for b in ["b", "c", "d", "e", "f"]: X = identity_block(X, f=3, filters=[256, 256, 1024], stage=4, block=b)
    X = convolutional_block(X, f=3, filters=[512, 512, 2048], stage=5, block="a", s=2)
    X = identity_block(X, f=3, filters=[512, 512, 2048], stage=5, block="b")
    X = identity_block(X, f=3, filters=[512, 512, 2048], stage=5, block="c")
    X = AveragePooling2D((2, 2), padding="same")(X)
    X = Flatten()(X)
    X = Dense(classes, activation="softmax", kernel_initializer=glorot_uniform(seed=0))(X)
    return Model(inputs=X_input, outputs=X, name="ResNet50_SE")

def ResNet50V2_SE(input_shape, classes, include_top=True, preact=True, use_bias=True, pooling='max'):
    img_input = Input(shape=input_shape)
    x = ZeroPadding2D(padding=((3, 3), (3, 3)), name='conv1_pad')(img_input)
    x = Conv2D(64, 7, strides=2, use_bias=use_bias, name='conv1_conv')(x)
    if not preact:
        x = BatchNormalization(name='conv1_bn')(x)
        x = Activation('relu', name='conv1_relu')(x)
    x = ZeroPadding2D(padding=((1, 1), (1, 1)), name='pool1_pad')(x)
    x = MaxPooling2D(3, strides=2, name='pool1_pool')(x)
    x = stack2(x, 64, 3, name='conv2')
    x = stack2(x, 128, 4, name='conv3')
    x = stack2(x, 256, 6, name='conv4')
    x = stack2(x, 512, 3, stride1=1, name='conv5')
    if preact:
        x = BatchNormalization(name='post_bn')(x)
        x = Activation('relu', name='post_relu')(x)
    if include_top:
        x = GlobalAveragePooling2D(name='avg_pool')(x)
        x = Flatten()(x)
        x = Dense(512, activation='relu')(x)
        x = Dense(classes, activation='softmax', name='predictions')(x)
    else:
        if pooling == 'avg': x = GlobalAveragePooling2D(name='avg_pool')(x)
        elif pooling == 'max': x = GlobalMaxPooling2D(name='max_pool')(x)
    return Model(img_input, x, name="ResNet50V2_SE")

# ==========================================
# 5. 调试与 GPU 性能测试
# ==========================================
def run_debug_and_profile(model_type="v2"):
    print("\n" + "="*50)
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus: tf.config.experimental.set_memory_growth(gpu, True)
            print(f"✅ 已检测到 GPU: {gpus[0].name}")
        except RuntimeError as e: print(f"❌ 显存配置异常: {e}")
    
    input_shape, num_classes = (32, 32, 3), 11
    print(f"🚀 正在构建 SE-ResNet50 ({model_type}) 模型...")
    model = ResNet50V2_SE(input_shape=input_shape, classes=num_classes) if model_type == "v2" else ResNet50_SE(input_shape=input_shape, classes=num_classes)
    model.summary()

    print("\n⚡ 开始 GPU 性能基准测试...")
    batch_size, num_steps = 64, 50
    dummy_data = tf.random.uniform((batch_size, *input_shape))
    for _ in range(5): _ = model(dummy_data, training=False) # Warm-up
    
    start_time = time.time()
    for _ in range(num_steps): _ = model(dummy_data, training=False)
    total_time = time.time() - start_time
    fps = (batch_size * num_steps) / total_time
    print(f"⏱️ 总耗时: {total_time:.4f}s | 🚀 吞吐量: {fps:.2f} images/sec\n" + "="*50)

if __name__ == "__main__":
    run_debug_and_profile(model_type="v2")