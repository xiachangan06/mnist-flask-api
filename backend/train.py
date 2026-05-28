import tensorflow as tf
from tensorflow.keras import datasets, layers, models
import os

# 如果model目录不存在则创建
if not os.path.exists('model'):
    os.makedirs('model')

# 加载MNIST数据集
(train_images, train_labels), (test_images, test_labels) = datasets.mnist.load_data()

# 数据归一化
train_images = train_images / 255.0
test_images = test_images / 255.0

# 创建模型
model = models.Sequential([
    
    # 输入层
    layers.Flatten(input_shape=(28, 28)),
    
    # 隐藏层
    layers.Dense(128, activation='relu'),
    
    # 输出层
    layers.Dense(10, activation='softmax')
])

# 编译模型
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 开始训练
model.fit(
    train_images,
    train_labels,
    epochs=3,
    validation_data=(test_images, test_labels)
)

# 保存模型
model.save('model/mnist.h5')

print("模型训练完成！")
print("模型已保存到 model/mnist.h5")