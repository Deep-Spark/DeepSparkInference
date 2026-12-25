# Stable Diffusion 1.5

## Model description

Stable Diffusion is a latent text-to-image diffusion model capable of generating photo-realistic images given any text input.

## Supported Environments

| GPU | [SDK](https://developer.iluvatar.com/downloads) | Release | Branch |
| :----: | :----: | :----: | :----: |
| MR-V100 | 5.0.0 | 26.09 | release/26.09 |
| MR-V100 | 4.4.0 | 26.06 | release/26.06 |

> **Note:** 请切换到与您的 SDK 版本对应的 Release 分支进行测试。请勿直接在 master 分支上运行测试，因为 master 分支可能包含与您的本地 SDK 版本不兼容的最新更改。
>
> 切换分支命令示例：`git checkout release/26.09`

## Model Preparation

### Prepare Resources

Download the runwayml/stable-diffusion-v1-5 from [huggingface page](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5).

```bash
cd stable-diffusion
mkdir -p data/
ln -s /path/to/stable-diffusion-v1-5 ./data/
```

### Install Dependencies

```bash
# Install libGL
## CentOS
yum install -y mesa-libGL
## Ubuntu
apt install -y libgl1-mesa-glx

pip3 install http://files.deepspark.org.cn:880/deepspark/add-ons/diffusers-0.31.0-py3-none-any.whl
pip3 install -r requirements.txt
```

## Model Inference

```bash
export ENABLE_IXFORMER_INFERENCE=1
python3 demo.py
```

## References

- [diffusers](https://github.com/huggingface/diffusers)
