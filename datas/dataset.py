import numpy as np
import tensorflow as tf
from keras.utils import to_categorical
import medmnist

def ensure_three_channels(grayscale_images):
    """
    判断图像通道数，如果是单通道（灰度图）则通过复制通道扩展为三通道（RGB）。
    """
    if grayscale_images.ndim == 3:
        # 形状从 (N, H, W) 变为 (N, H, W, 1)
        grayscale_images = np.expand_dims(grayscale_images, axis=-1)
        # 使用 TF 算子转为 RGB (N, H, W, 3)
        rgb_images = tf.image.grayscale_to_rgb(tf.convert_to_tensor(grayscale_images)).numpy()
    else:
        rgb_images = grayscale_images
    return rgb_images

def load_medmnist_data(dataset_name="OrganSMNIST", target_size=(32, 32)):
    """
    加载 MedMNIST 数据集并进行预处理。
    """
    # 动态获取数据集类
    dataset_class = getattr(medmnist, dataset_name)
    
    # 1. 下载并加载原始数据
    train_data = dataset_class(split='train', download=True)
    val_data = dataset_class(split='val', download=True)
    test_data = dataset_class(split='test', download=True)

    # 自动获取该数据集的类别数量 (用于 One-hot 编码)
    # MedMNIST 每个类都有一个 info 属性
    info = train_data.info
    num_classes = len(info['label'])

    def preprocess(imgs, labels):
        # 通道转换
        imgs = ensure_three_channels(imgs)
        # 归一化并转为 float32
        imgs = imgs.astype(np.float32) / 255.0
        # 尺寸调整 (针对 ResNet 结构通常需要 32x32 或更大)
        imgs = tf.image.resize(imgs, target_size)
        # 标签转为 One-hot 编码
        labels = to_categorical(labels, num_classes=num_classes)
        return imgs.numpy(), labels # 转回 numpy 方便后续处理

    # 2. 执行预处理
    x_train, y_train = preprocess(train_data.imgs, train_data.labels)
    x_val, y_val = preprocess(val_data.imgs, val_data.labels)
    x_test, y_test = preprocess(test_data.imgs, test_data.labels)
    
    print(f"✅ 数据集 {dataset_name} 加载完成:")
    print(f"   训练集: {x_train.shape}, 类别数: {num_classes}")
    
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)

if __name__ == "__main__":
    print("🚀 开始测试数据加载...")
    try:
        (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_medmnist_data("OrganSMNIST")
        print("✅ 数据加载成功！")
        print(f"训练集形状: {x_train.shape}")
        print(f"标签集形状: {y_train.shape}")
    except Exception as e:
        print(f"❌ 加载失败，错误原因: {e}")