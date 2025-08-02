python = 3.8

pip install -r requirements.txt
下载


量子用gpu要下载如下包：

1️⃣

pip install pennylane-lightning[gpu]

如果不行，下面这个：

pip install pennylane-lightning-gpu

2️⃣

根据张的CUDA版本安装CuPy

CUDA 11.x

pip install cupy-cuda11x

CUDA 12.x  

pip install cupy-cuda12x

或者让CuPy自动检测

pip install cupy