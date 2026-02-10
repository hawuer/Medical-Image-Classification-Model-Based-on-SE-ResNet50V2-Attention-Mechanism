import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
import numpy as np
import os

def plot_history(history):
    # 创建画布
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # 1. 绘制 Loss 曲线
    ax1.plot(history.history['loss'], label='train_loss')
    ax1.plot(history.history['val_loss'], label='val_loss')
    ax1.set_title('Model Loss')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()
    
    # 2. 绘制 Accuracy 曲线
    ax2.plot(history.history['acc'], label='train_acc')
    ax2.plot(history.history['val_acc'], label='val_acc')
    ax2.set_title('Model Accuracy')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy')
    ax2.legend()

    # =============================================================
    # 【修改位置】手动指定保存路径
    # =============================================================
    save_path = r'F:\复现图像生成'
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    # 文件名建议加上时间戳或模型名，防止覆盖
    file_full_path = os.path.join(save_path, 'resnet_training_plot.png')
    
    plt.savefig(file_full_path) # 执行保存
    print(f"✅ 训练曲线图已成功保存至: {file_full_path}")
    
    # 重要：关闭画布，释放内存，且不会弹出窗口阻塞程序
    plt.close()

def evaluate_model(model, x_test, y_test):
    # 预测并评估
    pred = model.predict(x_test)
    y_pre = np.argmax(pred, axis=-1)
    y_true = np.argmax(y_test, axis=-1) if y_test.ndim > 1 else y_test
    
    print("\n" + "="*30)
    print("📋 测试集分类报告:")
    print(classification_report(y_true, y_pre))
    
    # 计算混淆矩阵并保存
    cm = confusion_matrix(y_true, y_pre)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap=plt.cm.Blues)
    
    cm_save_path = r'F:\复现图像生成\confusion_matrix.png'
    plt.savefig(cm_save_path)
    print(f"✅ 混淆矩阵图已保存至: {cm_save_path}")
    plt.close()