bash scripts/install_vllm_sglang_mcore.sh

# pip install numpy==2.2.6

# 默认的transformers==4.56.1在训练qwen2.5-vl的多轮多模态对话时会随机hang up
pip install transformers==4.57.0

pip install --no-deps -e .

# pip3 install --no-build-isolation transformer_engine[pytorch]==2.8.0

# # git clone https://github.com/ISEEKYAN/mbridge
# cd mbridge
pip install ./mbridge
# cd ..

pip install oss2
pip install decord