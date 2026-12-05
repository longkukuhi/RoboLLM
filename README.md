# RoboLLM

RoboLLM uses BEiT-3 for two ARMBench tasks: identifying a picked object by retrieving reference images and detecting defects in images of objects. The paper was accepted at ICRA 2024. [Paper](https://arxiv.org/abs/2310.10221) · [PDF](https://arxiv.org/pdf/2310.10221).

**Hugging Face downloads** · [Model weights](https://huggingface.co/longkuku/RoboLLM/tree/main) · [Identification splits](https://huggingface.co/datasets/longkuku/ARMBench-RoboLLM-RoboEye/tree/main/identification) · [Defect splits](https://huggingface.co/datasets/longkuku/ARMBench-RoboLLM-RoboEye/tree/main/defect)

## Contact

I completed my PhD at the University of Glasgow and have since left the university. I no longer receive email at the Glasgow address listed for me in the paper. If you have questions about this work, please email me at <longkukuhi@gmail.com>.

— Zijun Long

## Choose a task and checkpoint

All four fine-tuned checkpoints are also available together on Hugging Face. The model card lists the filename for each task. [RoboLLM weights and checksums](https://huggingface.co/longkuku/RoboLLM)

| Task | Input | Hugging Face weights | Google Drive weights |
| --- | --- | --- | --- |
| Object identification | Pick images, product references and split JSON files | [Base, whole gallery](https://huggingface.co/longkuku/RoboLLM/resolve/main/RoboLLM_base_id_whole.pth) · [Base, within basket](https://huggingface.co/longkuku/RoboLLM/resolve/main/RoboLLM_base_id_basket.pth) | [Base, whole gallery](https://drive.google.com/file/d/1LoWcNV0Qu4jPEs650Ae2Bs8Ss3mFXs0u/view?usp=drive_web) · [Base, within basket](https://drive.google.com/file/d/1vNsvACmKT4rn5HJSc5LHppb5rfaggwqy/view?usp=drive_web) |
| Defect detection | Images, bounding boxes and labels in the split arrays | [Base](https://huggingface.co/longkuku/RoboLLM/resolve/main/defection_base.pth) · [Large](https://huggingface.co/longkuku/RoboLLM/resolve/main/defection_large.pth) | [Base](https://drive.google.com/file/d/1ITsG0zN9NsYug_ECWtO5wQGDwH6Ijemy/view?usp=drive_web) · [Large](https://drive.google.com/file/d/1B7tR1r1G060wbycRlbrTcWn0vFqUEny-/view?usp=drive_web) |

The authors released these fine-tuned checkpoints in February 2024. To start from an upstream encoder, choose [BEiT-3 Base](https://conversationhub.blob.core.windows.net/beit-share-public/beit3/pretraining/beit3_base_patch16_224.pth?sv=2021-10-04&st=2023-06-08T11%3A16%3A02Z&se=2033-06-09T11%3A16%3A00Z&sr=c&sp=r&sig=N4pfCVmSeq4L4tS8QbrFVsX6f6q844eft8xSuXdxU48%3D) (12 layers, hidden size 768) or [BEiT-3 Large](https://conversationhub.blob.core.windows.net/beit-share-public/beit3/pretraining/beit3_large_patch16_224.pth?sv=2021-10-04&st=2023-06-08T11%3A16%3A02Z&se=2033-06-09T11%3A16%3A00Z&sr=c&sp=r&sig=N4pfCVmSeq4L4tS8QbrFVsX6f6q844eft8xSuXdxU48%3D) (24 layers, hidden size 1024). The examples below use Base. The repository includes the [SentencePiece tokenizer](beit3.spm). An [upstream copy](https://conversationhub.blob.core.windows.net/beit-share-public/beit3/sentencepiece/beit3.spm) is also available.

## Prepare the environment and data

Use a CUDA PyTorch environment compatible with the original PyTorch 1.8.1/CUDA 11.1 release. Install the project dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

For object identification, download the [corrected pick-only split files](https://drive.google.com/file/d/1VKfkmR5xIR9VfXaA5jmn2GamJrLYFSSn/view?usp=drive_web) and extract them into the ARMBench data root alongside `Picks/` and `Reference_Images/`. For multi-view experiments, also extract the [3-to-1 split files](https://drive.google.com/file/d/11I9h2IF2hydFPeg_fL95PApL8rCqAuj_/view?usp=drive_web).

Hugging Face mirrors both archives and provides a Python example for looking up a test pick. [Identification splits](https://huggingface.co/datasets/longkuku/ARMBench-RoboLLM-RoboEye)

| Identification split (Hugging Face download) | Training picks | Test picks | Test index |
| --- | ---: | ---: | --- |
| [Pick image only](https://huggingface.co/datasets/longkuku/ARMBench-RoboLLM-RoboEye/resolve/main/identification/ID_json_files.zip) | 185,493 | 50,000 | `all_test_data.json` |
| [Three views per pick](https://huggingface.co/datasets/longkuku/ARMBench-RoboLLM-RoboEye/resolve/main/identification/ID_json_3t1.zip) | 158,678 | 43,548 | `test_data_3t1.json` |

**Split correction (December 2026).** The previous `ID_json_files.zip` contained only the 6,452 test picks and 26,815 training picks outside the three-view subset. If you downloaded it previously, extract the corrected ZIP over the old indexes. The pick-only test index now matches all 50,000 IDs in the official ARMBench `testset`, in the same order. The training index includes the 185,493 official training picks with a positive reference image. Two additional official training picks have no positive reference images. Each pick keeps its original label and within-basket candidates. The corrected ZIP has SHA-256 `97b6bc7c4f257dc25c599b293fc00e89fbf582b7c2bffc5af7a194a96e437cb3`.

The ZIP also includes the original whole-gallery index, `all_test_ref_img_paths.json`, with 185,031 reference images across 46,577 products. The data and official split are from [Amazon ARMBench](https://www.armbench.com/).

### Prepare the defect detection splits

The verified portable archive contains `train_data.npy` and `test_data.npy` and loads with `allow_pickle=False`. The original archive also includes the polygon annotations. Both preserve the same image order, crop boxes and class labels. Extract one of the two archives. [Portable split download](https://huggingface.co/datasets/longkuku/ARMBench-RoboLLM-RoboEye/resolve/main/defect/RoboLLM-defect-splits.zip) · [Original split download](https://huggingface.co/datasets/longkuku/ARMBench-RoboLLM-RoboEye/resolve/main/defect/defection_data.zip) · [SHA-256 checksums](https://huggingface.co/datasets/longkuku/ARMBench-RoboLLM-RoboEye/blob/main/checksums.json)

Download Amazon's [ARMBench image defect data](https://www.armbench.com/defects.html). Put the two RoboLLM defect split files into the directory that contains `data/`, and pass that directory as `--data_path`. For example, with `DATA=/path/to/armbench-defects-image` you should have

```text
$DATA/
  train_data.npy
  test_data.npy
  data/<pick_id>/<image_id>.jpg
```

The ICRA 2024 experiment used 26,496 training image records and 15,400 test image records. The loader reads three fields from each row. `image` is a JPEG path relative to `$DATA`, `box` holds pixel coordinates `(left, top, right, bottom)`, and `label` is `0` for multi-pick, `1` for nominal or `2` for package-defect. An all-zero box uses the full image. [Defect loader](armbench/defection_datasets.py)

For a portable NumPy split, the structured dtype below matches the verified arrays. Replace the example with real records and save the training and test arrays separately. Use a wider string field if your own relative paths exceed 54 characters.

```python
import numpy as np

dtype = [("image", "U54"), ("box", "<i4", (4,)), ("label", "<i8")]
rows = np.array([("data/example_pick/example_image.jpg", (0, 0, 0, 0), 1)], dtype=dtype)
np.save("train_data.npy", rows, allow_pickle=False)
```

The original archive also records polygon metadata and uses Windows-style relative paths. The loader accepts both path formats. Image data and annotations are from Amazon ARMBench. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Run a task

Set `DATA` and `WEIGHTS` to the prepared dataset root and the matching BEiT-3 initialization checkpoint. Run these examples from the repository root.

```bash
DATA=/path/to/armbench
WEIGHTS=/path/to/beit3_base_patch16_224.pth

python -m armbench.ID --model beit3_base_patch16_224 --input_size 224 \
  --task armbenchpick1to1 --data_path "$DATA" --sentencepiece_model beit3.spm \
  --finetune "$WEIGHTS" --output_dir runs/id --log_dir logs/id \
  --batch_size 128 --layer_decay 0.65 --lr 2e-4 --epochs 30 \
  --warmup_epochs 3 --drop_path 0.2 --weight_decay 0.05 --save_ckpt_freq 1

python -m armbench.defection_id --model beit3_base_patch16_224 --input_size 224 \
  --task defection1by1 --data_path "$DATA" --sentencepiece_model beit3.spm \
  --finetune "$WEIGHTS" --output_dir runs/defect --log_dir logs/defect \
  --batch_size 128 --layer_decay 0.65 --lr 2e-4 --epochs 30 \
  --warmup_epochs 3 --drop_path 0.2 --weight_decay 0.05 --save_ckpt_freq 1
```

Identification evaluates against each pick’s basket by default. To evaluate against the whole gallery, pass `--gallery all`. The pick-only ZIP supplies `all_test_ref_img_paths.json` in the data root. The file maps product IDs to lists of filenames under `Reference_Images/<product ID>/`. Use `armbench3t1` for multi-view identification. During training, a separate validation split selects the best checkpoint when its indexes are available. With training and test data alone, the examples save regular checkpoints and leave the test set for final evaluation. Use `--validation_split test` to reproduce the original test-based selection protocol, or `--eval_freq 0` to skip training-time evaluation. For test evaluation, pass `--eval` and set `--finetune` to the fine-tuned checkpoint for the chosen task and model size.

## Citation
```bibtex
@misc{long2023robollm,
      title={RoboLLM: Robotic Vision Tasks Grounded on Multimodal Large Language Models}, 
      author={Zijun Long and George Killick and Richard McCreadie and Gerardo Aragon Camarasa},
      year={2023},
      eprint={2310.10221},
      archivePrefix={arXiv},
      primaryClass={cs.RO}
}
```

## Acknowledgments

This repository is built using the [BEiT](https://github.com/microsoft/unilm/tree/master/beit), the [BEiTv2](https://github.com/microsoft/unilm/tree/master/beit2), the [BEiTv3](https://github.com/microsoft/unilm/tree/master/beit3), the [CLIP](https://github.com/openai/CLIP), the [open_clip](https://github.com/mlfoundations/open_clip), the [Oscar](https://github.com/microsoft/Oscar), the [DeiT](https://github.com/facebookresearch/deit), the [Dino](https://github.com/facebookresearch/dino) repository and the [timm](https://github.com/rwightman/pytorch-image-models) library.


The original release points to the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct). A repository-level license file is absent from the default branch.
