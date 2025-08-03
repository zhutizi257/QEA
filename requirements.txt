python = 3.9

pip install -r requirements.txt


A6000 python=3.9 cuda11.6

numpy==1.24.3


pip install torch==1.12.0+cu116 torchvision==0.13.0+cu116 torchaudio==0.12.0 \
    --extra-index-url https://download.pytorch.org/whl/cu116

# conda通常有更好的预编译包
conda install -c conda-forge pennylane-lightning-gpu

PennyLane==0.36.0
pip install pennylane-lightning==0.37.0


pip install cupy-cuda11x


datasets==3.1.0
tqdm==4.67.1
transformers==4.46.3
accelerate==1.0.1