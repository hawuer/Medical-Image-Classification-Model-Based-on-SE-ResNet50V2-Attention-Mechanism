import os
import sys
import tensorflow as tf

# 1. 【路径配置】手动添加项目根目录地址
project_root = r'E:\Workspace\Medical Image Classification Model Based on SE-ResNet50V2 Attention Mechanism'
sys.path.append(project_root)

# =============================================================
# 2. 【文件引用】严格引用您原始的文件和函数名
# =============================================================
# 从 datas/dataset.py 引用数据加载函数
from datas.dataset import load_medmnist_data 

# 从 models/resnet.py 引用模型构建函数
from models.resnet import resnet50model, resnet50v2model 

# 从 utils/metrics.py 引用评估工具
from utils.metrics import plot_history, evaluate_model 

from keras.callbacks import ModelCheckpoint

# --- GPU 性能优化设置 ---
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

# =============================================================
# 3. 【执行逻辑】
# =============================================================

# 加载数据 (调用 datas/dataset.py)
dataset_name = "OrganSMNIST"
(x_train, y_train), (x_val, y_val), (x_test, y_test) = load_medmnist_data(dataset_name)

# 构建模型 (调用 models/resnet.py)
# 这里使用您原来的 resnet50model 名字，不作修改
model = resnet50model(input_shape=(32, 32, 3), classes=y_train.shape[1])

# 配置优化器与损失函数
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['acc'])

# 设置保存地址
save_dir = os.path.join(project_root, 'checkpoints', 'resnet50_baseline')
os.makedirs(save_dir, exist_ok=True)
checkpoint_path = os.path.join(save_dir, 'best_model.h5')

# 训练配置
checkpoint = ModelCheckpoint(checkpoint_path, monitor='val_acc', verbose=1, save_best_only=True)

# 开始训练
print(f"🚀 正在启动 ResNet50 基础版本训练...")
history = model.fit(
    x_train, y_train, 
    epochs=30, 
    batch_size=64, 
    validation_data=(x_val, y_val), 
    callbacks=[checkpoint]
)

# 4. 评估结果 (调用 utils/metrics.py)
plot_history(history)
evaluate_model(model, x_test, y_test)