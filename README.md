# RoboLLM

RoboLLM uses BEiT-3 for two ARMBench tasks: identifying a picked object by retrieving reference images and detecting defects in images of objects. The paper was accepted at ICRA 2024. [Paper](https://arxiv.org/abs/2310.10221) · [PDF](https://arxiv.org/pdf/2310.10221).

## Contact

I completed my PhD at the University of Glasgow and have since left the university. I no longer receive email at the Glasgow address listed for me in the paper. If you have questions about this work, please email me at <longkukuhi@gmail.com>.

— Zijun Long

## Choose a task and checkpoint

| Task | Input | Fine-tuned weights |
| --- | --- | --- |
| Object identification | Pick images, product references and split JSON files | [Base, whole gallery](https://drive.google.com/file/d/1LoWcNV0Qu4jPEs650Ae2Bs8Ss3mFXs0u/view?usp=drive_web) · [Base, within basket](https://drive.google.com/file/d/1vNsvACmKT4rn5HJSc5LHppb5rfaggwqy/view?usp=drive_web) |
| Defect detection | Images, bounding boxes and labels in the split arrays | [Base](https://drive.google.com/file/d/1ITsG0zN9NsYug_ECWtO5wQGDwH6Ijemy/view?usp=drive_web) · [Large](https://drive.google.com/file/d/1B7tR1r1G060wbycRlbrTcWn0vFqUEny-/view?usp=drive_web) |

The authors released these fine-tuned checkpoints in February 2024. To start from an upstream encoder, choose [BEiT-3 Base](https://conversationhub.blob.core.windows.net/beit-share-public/beit3/pretraining/beit3_base_patch16_224.pth?sv=2021-10-04&st=2023-06-08T11%3A16%3A02Z&se=2033-06-09T11%3A16%3A00Z&sr=c&sp=r&sig=N4pfCVmSeq4L4tS8QbrFVsX6f6q844eft8xSuXdxU48%3D) (12 layers, hidden size 768) or [BEiT-3 Large](https://conversationhub.blob.core.windows.net/beit-share-public/beit3/pretraining/beit3_large_patch16_224.pth?sv=2021-10-04&st=2023-06-08T11%3A16%3A02Z&se=2033-06-09T11%3A16%3A00Z&sr=c&sp=r&sig=N4pfCVmSeq4L4tS8QbrFVsX6f6q844eft8xSuXdxU48%3D) (24 layers, hidden size 1024). The examples below use Base. The repository includes the [SentencePiece tokenizer](beit3.spm). An [upstream copy](https://conversationhub.blob.core.windows.net/beit-share-public/beit3/sentencepiece/beit3.spm) is also available.

## Prepare the environment and data

Use a CUDA PyTorch environment compatible with the original PyTorch 1.8.1/CUDA 11.1 release. Install the project dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

For object identification, download the [corrected pick-only split files](https://drive.google.com/file/d/1VKfkmR5xIR9VfXaA5jmn2GamJrLYFSSn/view?usp=drive_web) and extract them into the ARMBench data root alongside `Picks/` and `Reference_Images/`. For multi-view experiments, also extract the [3-to-1 split files](https://drive.google.com/file/d/11I9h2IF2hydFPeg_fL95PApL8rCqAuj_/view?usp=drive_web).

| Identification protocol | Training picks | Test picks | Test index |
| --- | ---: | ---: | --- |
| Pick image only | 185,493 | 50,000 | `all_test_data.json` |
| Three views per pick | 158,678 | 43,548 | `test_data_3t1.json` |

**Split correction (December 2026).** The previous `ID_json_files.zip` contained only the 6,452 test picks and 26,815 training picks outside the three-view subset. If you downloaded it previously, extract the corrected ZIP over the old indexes. The pick-only test index now matches all 50,000 IDs in the official ARMBench `testset`, in the same order. The training index includes the 185,493 official training picks with a positive reference image. Two additional official training picks have no positive reference images. Each pick keeps its original label and within-basket candidates. The corrected ZIP has SHA-256 `97b6bc7c4f257dc25c599b293fc00e89fbf582b7c2bffc5af7a194a96e437cb3`.

The ZIP also includes the original whole-gallery index, `all_test_ref_img_paths.json`, with 185,031 reference images across 46,577 products. The data and official split are from [Amazon ARMBench](https://www.armbench.com/).

### Prepare the defect detection splits

Download the [RoboLLM defect splits](https://github.com/longkukuhi/RoboLLM/releases/download/defect-splits-v1/RoboLLM-defect-splits.zip) and Amazon's [ARMBench image defect data](https://www.armbench.com/defects.html). Extract the split ZIP into the directory that contains `data/`, and pass that directory as `--data_path`. For example, with `DATA=/path/to/armbench-defects-image` you should have

```text
$DATA/
  train_data.npy
  test_data.npy
  data/<pick_id>/<image_id>.jpg
```

The release contains 26,496 training image records and 15,400 test image records from the ICRA 2024 experiment. Each row has an `image` path relative to `$DATA`, a `box` in pixels `(left, top, right, bottom)`, and a `label` (`0` multi-pick, `1` nominal, `2` package-defect). An all-zero box uses the full image. You can inspect a row with `np.load("test_data.npy", allow_pickle=False)[0]`. [Defect loader](armbench/defection_datasets.py)

The portable ZIP preserves every original image, box, label and row position. Its SHA-256 is `d6f85dbc73d91f5737b59ee4d48de2083971a954a4f5b357dc47ef5c52c1ea96`. The [same release](https://github.com/longkukuhi/RoboLLM/releases/tag/defect-splits-v1) also includes the original `defection_data.zip` with its polygon metadata and Windows-style paths. Image data and annotations are from Amazon ARMBench under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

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
