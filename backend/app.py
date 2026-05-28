from flask import Flask, request, jsonify
import tensorflow as tf
from PIL import Image
import numpy as np

# 创建Flask应用
app = Flask(__name__)

# 加载模型
model = tf.keras.models.load_model('model/mnist.h5')

# 图片预处理函数
def preprocess_image(image):

    # 转灰度图
    image = image.convert('L')

    # 调整为28x28
    image = image.resize((28, 28))

    # 转numpy数组
    image = np.array(image)

    # 颜色反转（非常重要）
    image = 255 - image

    # 归一化
    image = image / 255.0

    # 增加batch维度
    image = image.reshape(1, 28, 28)

    return image

# 首页测试
@app.route('/')
def home():
    return "MNIST Flask API Running"

# 预测接口
@app.route('/predict', methods=['POST'])
def predict():

    # 判断是否上传文件
    if 'file' not in request.files:
        return jsonify({
            'error': 'No file uploaded'
        })

    file = request.files['file']

    try:

        # 打开图片
        image = Image.open(file)

        # 图片预处理
        processed_image = preprocess_image(image)

        # 模型预测
        prediction = model.predict(processed_image)

        # 获取最大概率数字
        digit = int(np.argmax(prediction))

        # 获取置信度
        confidence = float(np.max(prediction))

        # 返回JSON
        return jsonify({
            'digit': digit,
            'confidence': round(confidence, 4)
        })

    except Exception as e:

        return jsonify({
            'error': str(e)
        })

# 启动Flask
if __name__ == '__main__':
    app.run(debug=True)