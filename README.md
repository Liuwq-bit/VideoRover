# Thinking Beyond Videos: Unifying Video Reasoning and Deep Research for Open-World Video Agents

<div align="center" style="font-size: 15pt">

<a href='https://liuwq-bit.github.io/VideoRover'><img src='https://img.shields.io/badge/Project-Page-green'></a>
<a href='https://arxiv.org/abs/2608.23329'><img src='https://img.shields.io/badge/Arxiv-2608.23329-red'></a>
<a href='https://github.com/Liuwq-bit/VideoRover'><img src='https://img.shields.io/badge/Code-Github-blue?logo=github'></a>
<br>
<a href='https://huggingface.co/Kling-Keye-Official/VideoRover'><img src='https://img.shields.io/badge/Model-VideoRover-orange'></a>
<a href='https://huggingface.co/datasets/Kling-Keye-Official/VideoRover'><img src='https://img.shields.io/badge/Dataset-SFT & RL-yellow'></a>
<a href='https://huggingface.co/datasets/Kling-Keye-Official/VideoRover-Bench'><img src='https://img.shields.io/badge/Benchmark-VideoRover Bench-blue'></a>

</div>


## Updates

- [2026/12/23] We released the evaluation code.
- [2026/12/22] We released the training code.
- [2026/12/20] We released the [model weights](https://huggingface.co/Kling-Keye-Official/VideoRover).
- [2026/12/17] 🎉🎉🎉 VideoRover has been accepted to **ICLR 2027**!
- [2026/11/22] We updated our [project page](https://liuwq-bit.github.io/VideoRover).
- [2026/11/21] We released the [training data](https://huggingface.co/datasets/Kling-Keye-Official/VideoRover) and [VideoRover-Bench](https://huggingface.co/datasets/Kling-Keye-Official/VideoRover-Bench).
- [2026/08/25] We released our [paper](https://arxiv.org/abs/2608.23329) and [project page](https://liuwq-bit.github.io/VideoRover).

## TODO

- [x] Release training data
- [x] Release VideoRover-Bench
- [x] Release model weights
- [x] Release training code
- [x] Release evaluation code

## Installation

```bash
git clone https://github.com/Liuwq-bit/VideoRover.git
cd VideoRover
```

Run the commands below from the repository root unless a step specifies another directory. Use separate Conda environments for SFT and RL because they require different versions of vLLM and Transformers.

### SFT environment

Install this environment on the SFT nodes and on the host that runs the [webpage summarization service](#webpage-summarization).

```bash
conda create -n videorover_sft python=3.12 -y
conda activate videorover_sft

pip install https://github.com/vllm-project/vllm/releases/download/v0.18.0/vllm-0.18.0-cp38-abi3-manylinux_2_31_x86_64.whl
pip install --upgrade 'ms-swift[all]==4.2.0'
pip install transformers==5.8.1
pip install 'transformer_engine[pytorch]==2.5.0'
pip install megatron-core==0.16.1 mcore_bridge==1.2.3
pip install decord qwen_vl_utils
```

### RL environment

Install this environment on each RL training node.

```bash
conda create -n videorover_rl python=3.12 -y
conda activate videorover_rl

cd verl
USE_MEGATRON=1 bash scripts/install_vllm_sglang_mcore.sh
pip install transformers==4.57.6
pip install --no-deps -e .
pip install ./mbridge
pip install oss2 decord
cd ..
```

## FlashAttention

Run the following commands in the FlashAttention source directory:

```bash
git clone https://github.com/Dao-AILab/flash-attention/
cd flash-attention
git checkout v2.7.4.post1
git submodule update --init --recursive
MAX_JOBS=64 python setup.py install
cd ..
```

## Training

The default scripts use **four nodes with eight GPUs each** for both stages. RL starts from an SFT checkpoint and requires one additional GPU for webpage summarization.

### Data preparation

Download the [VideoRover training data](https://huggingface.co/datasets/Kling-Keye-Official/VideoRover) and extract the videos for each stage. Create the data directories before placing the annotation files.

```bash
mkdir -p sft/data verl/data
```

| Stage | Download | Save as | Training input |
| --- | --- | --- | --- |
| SFT | [sft_data.jsonl](https://huggingface.co/datasets/Kling-Keye-Official/VideoRover/blob/main/sft_data.jsonl) | `sft/data/sft_data.jsonl` | Use the JSONL file directly |
| RL | [rl_data.jsonl](https://huggingface.co/datasets/Kling-Keye-Official/VideoRover/blob/main/rl_data.jsonl) | `verl/data/rl_data.jsonl` | Convert to `verl/data/rl_train_data.parquet` |

Make sure every training node can read the annotations and videos at the same paths. For SFT, check that the video paths in the JSONL file resolve from the repository root.

For RL, run the [converter](verl/data/convert_rl_data.py) once. Set `--video-dir` to the directory containing the extracted MP4 files.

```bash
conda activate videorover_rl
python verl/data/convert_rl_data.py --video-dir /absolute/path/to/rl_data/video
```

Omit `--video-dir` to preserve the original video paths. The converter overwrites its output file. Use `--input` and `--output` to change the default paths.

[VideoRover-Bench](https://huggingface.co/datasets/Kling-Keye-Official/VideoRover-Bench) is a separate evaluation dataset.

### SFT

Set `MASTER_ADDR` in all four [SFT scripts](sft/) to the IP address of node 0. Use the same `MASTER_PORT` on every node (default `29500`).

Activate `videorover_sft` on each node and run only the command for that node.

| Node | Command |
| --- | --- |
| 0 | `bash sft/sft_8b_megatron_node_0.sh` |
| 1 | `bash sft/sft_8b_megatron_node_1.sh` |
| 2 | `bash sft/sft_8b_megatron_node_2.sh` |
| 3 | `bash sft/sft_8b_megatron_node_3.sh` |

SFT checkpoints are saved under `sft/ckpt/sft_qwen3vl_8b_megatron/`. Choose one of these checkpoints to initialize RL.

### RL

#### Tool configuration

RL training and evaluation use the same [root `.env`](.env) and [tool configuration](utils/videorover_tool_config.yaml). The latter defines the tools and the frame sampling settings for `crop_video`. Configure the services below before starting Ray or running evaluation.

| Service | Setup |
| --- | --- |
| Text and image search | Get a [Serper](https://serper.dev/) API key. Both search tools use `SERP_API_KEY` with the URLs below. |
| Webpage reading | Get a [Jina Reader](https://jina.ai/reader/) API key so the `visit` tool can fetch webpages. |
| Image storage | [Create an Alibaba Cloud OSS bucket](https://www.alibabacloud.com/help/en/oss/user-guide/console-quick-start) and grant a RAM user permission to upload frames. Set `OSS_ENDPOINT` to the [regional public endpoint](https://www.alibabacloud.com/help/en/oss/user-guide/regions-and-endpoints) without the bucket name. |
| Answer judging | Provide an OpenAI-compatible chat completions endpoint and set `JUDGE_MODEL` to a model it serves. If all four attempts fail, the answer receives zero reward. |
| Webpage summarization | Deploy the [single-GPU summarization service](#webpage-summarization) and configure its address on each training node. |

Image search uploads video frames to OSS and sends unsigned URLs to Serper. Allow anonymous reads only for frames you intend to share. The example below uses the Singapore endpoint.

The repository tracks `.env` as a public template. Keep credentials in shell variables or a private file outside the repository. Set the following on each node before starting Ray or evaluation. Shell variables take precedence over the private file, which overrides the repository defaults.

```bash
export VIDEOROVER_ENV_FILE=/absolute/path/to/private.env
```

Example private file

```dotenv
SERP_API_KEY=<your-serper-api-key>
TEXT_SEARCH_URL=https://google.serper.dev/search
IMAGE_SEARCH_URL=https://google.serper.dev/lens

JINA_API_KEY=<your-jina-api-key>
READER_URL=https://r.jina.ai

OSS_ACCESS_KEY_ID=<your-ram-access-key-id>
OSS_ACCESS_KEY_SECRET=<your-ram-access-key-secret>
OSS_ENDPOINT=https://oss-ap-southeast-1.aliyuncs.com
OSS_BUCKET_NAME=<your-bucket-name>

JUDGE_BASE_URL=<your-openai-compatible-base-url>
JUDGE_API_KEY=<your-judge-api-key>
JUDGE_MODEL=gpt-4o-mini
```

##### Webpage summarization

**RL training and evaluation require this service.** The `visit` tool uses Qwen3-VL-30B-A3B-Instruct to extract evidence and summarize webpages for the current search goal.

On the inference host, reserve one GPU outside the training pool. Run the [deployment script](utils/extract_model.sh) with the index of that GPU.

```bash
conda activate videorover_sft
CUDA_VISIBLE_DEVICES=0 bash utils/extract_model.sh
```

The script uses ms-swift with the vLLM backend and loads `Qwen/Qwen3-VL-30B-A3B-Instruct` by default. Set `MODEL_PATH` to use a local checkpoint. Keep the service running throughout the run and restrict access to port `8101` to the nodes that need it.

For a remote service, add both variables to the private configuration on each client node. Replace `10.0.0.2` with the inference host's private IP address. The tool appends `/v1/chat/completions` to the base URL.

```dotenv
EXTRACT_URL=http://10.0.0.2:8101
EXTRACT_MODEL=Qwen3-VL-30B-A3B-Instruct
```

#### Launch training

On **all four training nodes**, activate the RL environment and set `HEAD_NODE_IP` to the private IP address of the Ray head node. Replace the example address below.

```bash
conda activate videorover_rl
```

On the **head node**, start Ray.

```bash
ray start --head --node-ip-address="<HEAD_NODE_IP>" --port=6379 --num-gpus=8
```

On **each of the three worker nodes**, join the cluster.

```bash
ray start --address="<HEAD_NODE_IP>:6379" --num-gpus=8
```

Back on the **head node**, run `ray status` to verify that all four nodes are connected. Set `REF_MODEL_PATH` to the absolute path of the SFT checkpoint, accessible at the same path on every node. Start the [RL training script](verl/recipe/videorover/run_videorover_megatron_grpo_qwen3vl_multinode.sh) from the repository root.

```bash
cd verl
REF_MODEL_PATH=/absolute/path/to/sft/checkpoint \
    NNODES=4 NGPUS_PER_NODE=8 RAY_ADDRESS=auto \
    bash recipe/videorover/run_videorover_megatron_grpo_qwen3vl_multinode.sh
```

By default, RL checkpoints and logs are saved under `verl/ckpt/`. Set `SAVE_CHECKPOINT_DIR` to change the output directory.

## Evaluation

Run these commands from the repository root in the [SFT environment](#sft-environment).

```bash
conda activate videorover_sft
pip install openai httpx oss2 requests pillow av decord qwen-vl-utils tqdm pyyaml
```

### Benchmark data

| Benchmark | Annotations | Videos | Evaluation |
| --- | --- | --- | --- |
| [VideoDR](https://huggingface.co/datasets/Yu2020/VideoDR) | Save [VideoDR.csv](https://huggingface.co/datasets/Yu2020/VideoDR/blob/main/VideoDR.csv) as `eval/data/videodr/VideoDR.csv` | Extract [video.zip](https://huggingface.co/datasets/Yu2020/VideoDR/blob/main/video.zip) into `eval/data/videodr/video/` | 100 questions, overall accuracy |
| [VideoRover-Bench](https://huggingface.co/datasets/Kling-Keye-Official/VideoRover-Bench) | Save [bench_data.jsonl](https://huggingface.co/datasets/Kling-Keye-Official/VideoRover-Bench/blob/main/bench_data.jsonl) as `eval/data/videorover-bench/bench_data.jsonl` | Extract all [video archives](https://huggingface.co/datasets/Kling-Keye-Official/VideoRover-Bench/tree/main/video) so the MP4 files are in `eval/data/videorover-bench/video/` | 300 questions, overall and grouped accuracy |

### Configuration and deployment

Use the [shared tool configuration](#tool-configuration) and judge credentials above. The defaults in [`.env`](.env) target local inference servers on ports `8000`–`8006` and the summarization service on port `8101`. Override `VLLM_BASE_URLS` and `VLLM_MODEL` if your deployment differs.

Start the [webpage summarization service](#webpage-summarization) on GPU 7 and the 64-frame inference servers on GPUs 0–6 in separate terminals. Activate `videorover_sft` in each terminal.

```bash
CUDA_VISIBLE_DEVICES=7 bash utils/extract_model.sh
```

```bash
bash eval/deploy_64.sh
```

### Inference and scoring

Once the servers are ready, run the commands for your benchmark. Use `--resume` to skip completed predictions.

**VideoDR** uses the first 100 questions in CSV order. Read the overall accuracy in `eval/outputs/videodr/judge_report.txt`.

```bash
python eval/eval.py --dataset videodr --resume
python eval/judge_by_gpt.py --dataset videodr
```

**VideoRover-Bench** reports overall accuracy in `eval/outputs/judge_report.txt` and accuracy by video length and difficulty in `eval/outputs/trajectories_judge_accuracy_by_bins.json`.

```bash
python eval/eval.py --dataset videorover-bench --resume
python eval/judge_by_gpt.py --dataset videorover-bench
python eval/summarize_judge_by_bins.py --dataset videorover-bench
```

## Acknowledgements

We thank the teams behind [ms-swift](https://github.com/modelscope/ms-swift), [verl](https://github.com/verl-project/verl), and [vLLM](https://github.com/vllm-project/vllm) for their open-source contributions.

We used [Vision-DeepResearch](https://github.com/Osilly/Vision-DeepResearch) as a reference when implementing VideoRover's tools.

## Citation

If you find our work useful, please consider citing:

```bibtex
@article{liu2026thinking,
  title={Thinking Beyond Videos: Unifying Video Reasoning and Deep Research for Open-World Video Agents},
  author={Liu, Wenqi and Ma, Shijie and Wang, Yunxiao and Liu, Meng and Su, Qile and Liu, Han and Hou, Bohan and Wang, Zeyu and Zheng, Xuanyu and Liu, Changyi and Zhang, Tianke and Fan, Haonan and Jiang, Kaiyu and Li, Yingxin and Chen, Jiankang and Wang, Xu and Fu, Hongyi and Wang, Jianxiong and Wen, Bin and Gao, Tingting and Li, Han and Yin, Jianhua and Wei, Yinwei and Song, Xuemeng},
  journal={arXiv preprint arXiv:2608.23329},
  year={2026}
}
```
