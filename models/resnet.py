import tensorflow as tf  # 必须先导入！
from keras.models import Sequential
from keras.layers import Dense, Flatten
from keras.applications import ResNet50, ResNet50V2

# 1. 显存管理配置（放在导入之后，定义模型之前）
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("✅ GPU 显存按需增长已开启")
    except RuntimeError as e:
        print(f"❌ 显存配置失败: {e}")

# 2. 模型定义
def resnet50model(input_shape, classes):
    conv_base = ResNet50(weights='imagenet', include_top=False, input_shape=input_shape)
    model = Sequential([
        conv_base,
        Flatten(),
        Dense(512, activation='relu'),
        Dense(classes, activation='softmax')
    ])
    conv_base.trainable = True
    return model

def resnet50v2model(input_shape, classes):
    conv_base = ResNet50V2(weights='imagenet', include_top=False, input_shape=input_shape)
    model = Sequential([
        conv_base,
        Flatten(),
        Dense(512, activation='relu'),
        Dense(classes, activation='softmax')
    ])
    conv_base.trainable = True
    return model

# 3. 测试/调试逻辑
if __name__ == "__main__":
    print("🚀 正在调试 ResNet 模块...")
    model = resnet50v2model(input_shape=(32, 32, 3), classes=11)
    model.summary()
    print("✅ 模型加载成功！")