import os
import sys
import tensorflow as tf

# =============================================================
# 1. 【文件地址手动配置】
# =============================================================
# 手动指定项目根目录，确保 Python 能找到 models/se_resnet.py
project_root = r'E:\Workspace\Medical Image Classification Model Based on SE-ResNet50V2 Attention Mechanism'
sys.path.append(project_root)

# 导入您的数据模块
from datas.dataset import load_medmnist_data 
# 【关键修改】：从 se_resnet 文件中引用 SE-ResNet50V2 模型
from models.se_resnet import ResNet50V2_SE 
# 导入评估工具
from utils.metrics import plot_history, evaluate_model 

from keras.callbacks import ModelCheckpoint

# --- GPU 性能优化设置 (RTX 3060/4090 D 必备) ---
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print("✅ GPU 显存按需增长已开启")

# =============================================================
# 2. 数据加载 (调用 datas/dataset.py)
# =============================================================
dataset_name = "OrganSMNIST"
(x_train, y_train), (x_val, y_val), (x_test, y_test) = load_medmnist_data(dataset_name)

# =============================================================
# 3. 模型构建与配置 (调用 models/se_resnet.py)
# =============================================================
print(f"🚀 正在初始化 SE-ResNet50V2 注意力机制模型...")
model = ResNet50V2_SE(input_shape=(32, 32, 3), classes=y_train.shape[1], pooling='max')

# 编译模型
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['acc'])

# =============================================================
# 4. 训练配置与地址设置
# =============================================================
# 修改保存文件夹，避免覆盖基础版模型
save_dir = os.path.join(project_root, 'checkpoints', 'se_resnet50v2_experiment')
os.makedirs(save_dir, exist_ok=True)

# 权重保存文件地址
model_file_path = os.path.join(save_dir, 'best_se_model.h5')
checkpoint = ModelCheckpoint(
    model_file_path, 
    monitor='val_acc', 
    verbose=1, 
    save_best_only=True
)

# =============================================================
# 5. 开始训练 (30 Epochs)
# =============================================================
print(f"🔥 开始执行 SE 版本的对比实验训练...")
history = model.fit(
    x_train, y_train, 
    epochs=30, 
    batch_size=64, # 建议使用 64 以发挥 GPU 性能
    validation_data=(x_val, y_val), 
    callbacks=[checkpoint]
)

# =============================================================
# 6. 自动保存曲线与评估结果 (调用 utils.metrics.py)
# 图像将自动保存到您指定的 F:\复现图像生成 目录
# =============================================================
plot_history(history)
evaluate_model(model, x_test, y_test)