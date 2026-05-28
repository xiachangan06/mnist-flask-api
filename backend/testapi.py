import requests

# 接口地址（和老师要求一模一样）
url = "http://127.0.0.1:5000/predict"

# 上传图片（换成你自己的图片路径）
file_path = r"C:\Users\Lenovo\Desktop\testdigit.jpg"  # 👈 改成你的数字图片

# 发送 POST 请求（form-data + file 格式）
with open(file_path, "rb") as f:
    data = {"file": f}
    response = requests.post(url, files=data)

# 输出结果
print("状态码:", response.status_code)
print("预测结果:", response.json())