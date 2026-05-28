# MNIST 手写数字识别系统
基于 TensorFlow 与 Flask 的手写数字识别 API 服务

## 技术栈
- Python
- Flask
- TensorFlow / Keras

## 功能
- MNIST 数字模型训练
- Flask 推理接口
- 图片上传预测
- JSON 格式返回结果

## API 接口
POST /predict

## 测试结果
```json
{
    "digit": 3,
    "confidence": 0.8515
}
