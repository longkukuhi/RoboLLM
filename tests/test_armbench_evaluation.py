from types import SimpleNamespace

import torch
from torch.utils.data import DistributedSampler

from armbench import engine


class PickSplit:
    def __len__(self):
        return 2

    def _get_pick_id(self, indices):
        return ["left" if i == 0 else "right" for i in indices]

    def _get_class_id(self, indices):
        return ["A" if i == 0 else "B" for i in indices]


class BasketReferences:
    def _get_per_pick_ref_ids(self, pick):
        return [0] if pick == "left" else [1, 2]

    def _get_item_id(self, indices):
        return [["A", "B", "A"][i] for i in indices]


def test_mixed_basket_sizes_and_out_of_order_reference_batches():
    handler = engine.ArmbenchHandler()
    handler.pick_ids = [torch.tensor([0]), torch.tensor([1])]
    handler.query_image_feats = [torch.tensor([[1., 0.]]), torch.tensor([[0., 1.]])]
    handler.ref_ids = [torch.tensor([2, 0]), torch.tensor([1])]
    handler.ref_image_feats = [torch.tensor([[0., 4.], [3., 0.]]), torch.tensor([[0., 1.]])]
    query_loader = SimpleNamespace(dataset=PickSplit(), sampler=range(2))
    ref_loader = SimpleNamespace(dataset=BasketReferences())
    metrics, key = handler.after_eval(query_loader, ref_loader)

    # The second pick ranks class A above B. B first appears at rank 2.
    assert metrics["tr_r1"] == 50
    assert [metrics[f"tr_r{k}"] for k in (2, 3, 5)] == [100, 100, 100]
    assert [metrics[f"acc_r{k}"] for k in (1, 2, 3, 5)] == [50] * 4
    assert metrics[key] == 0.6875


def test_defect_metrics_exclude_sampler_padding_and_allow_an_absent_class(monkeypatch):
    dataset = range(3)
    sampler = DistributedSampler(dataset, num_replicas=2, rank=1, shuffle=False)
    loader = SimpleNamespace(dataset=dataset, sampler=sampler)
    args = SimpleNamespace(mixup=0, cutmix=0, cutmix_minmax=None, label_smoothing=0)
    handler = engine.ImageclassificationHandler(args)
    handler.before_eval(None, loader)
    logits = torch.tensor([[0., 1., 0.], [0., 1., 0.]])
    handler.eval_batch(lambda image: image, logits, torch.tensor([1, 0]))
    # Rank 1 saw one real sample and one padding sample. Rank 0 saw two class-0 successes.
    monkeypatch.setattr(engine, "_sum_counts", lambda counts: counts + torch.diag(torch.tensor([2, 0, 0])))
    assert handler.after_eval() == ({"acc1": 100.0}, "acc1")


def test_whole_gallery_uses_returned_ids_and_clips_top_k():
    handler = engine.ArmbenchHandlerAllref()
    handler.pick_ids = [torch.tensor([0, 1])]
    handler.query_image_feats = [torch.eye(2)]
    handler.ref_ids = [torch.tensor([2, 0]), torch.tensor([1])]
    handler.ref_image_feats = [torch.tensor([[1., 1.], [3., 0.]]), torch.tensor([[0., 2.]])]
    loader = SimpleNamespace(dataset=PickSplit(), sampler=range(2))
    metrics, _ = handler.after_eval(loader, SimpleNamespace(dataset=BasketReferences()))
    assert metrics["tr_r1"] == metrics["tr_r5"] == 100
    assert metrics["acc_r1"] == 100
    assert metrics["acc_r5"] == 50


def test_last_partial_accumulation_window_updates_weights():
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(1.)
    optimizer = torch.optim.SGD(model.parameters(), lr=1.)
    batches = [{"x": torch.tensor([[x]])} for x in (1., 3., 5.)]

    class Scaler:
        def __call__(self, loss, optimizer, update_grad, **kwargs):
            loss.backward()
            if update_grad:
                optimizer.step()

        def state_dict(self):
            return {}

    handler = SimpleNamespace(train_batch=lambda model, x: {"loss": model(x).mean()})
    engine.train_one_epoch(model, batches, optimizer, torch.device("cpu"), handler,
                           0, 0, None, Scaler(), update_freq=2)
    # First update averages the gradients 1 and 3. The final update uses gradient 5.
    assert model.weight.item() == -6.


def test_defect_mixup_trains_with_soft_labels_on_input_device(monkeypatch):
    args = SimpleNamespace(mixup=1., cutmix=0., cutmix_minmax=None, mixup_prob=1.,
                           mixup_switch_prob=0.5, mixup_mode="batch", label_smoothing=0.)
    handler = engine.ImageclassificationHandler(args)
    monkeypatch.setattr(handler.mixup, "_params_per_batch", lambda: (0.25, False))
    images = torch.eye(3)
    labels = torch.arange(3)
    mixed, targets = handler.mixup(images.clone(), labels)
    expected = torch.tensor([[.25, .75, 0.], [.75, .25, 0.], [0., 0., 1.]])
    torch.testing.assert_allclose(mixed, expected)
    torch.testing.assert_allclose(targets, expected)
    model = torch.nn.Linear(3, 3)
    result = handler.train_batch(lambda image: model(image), images, labels)
    assert torch.isfinite(result["loss"])
    result["loss"].backward()


def test_checkpoint_selection_uses_validation_only_when_available(tmp_path):
    from armbench.armbench_datasets import evaluation_split

    args = SimpleNamespace(task="armbenchpick1to1", gallery="basket", data_path=tmp_path,
                           eval=False, eval_freq=1, validation_split="auto")
    for name in ("all_train_data.json", "all_test_data.json", "train_data.npy", "test_data.npy"):
        (tmp_path / name).touch()
    assert evaluation_split(args) is None
    (tmp_path / "all_val_data.json").touch()
    assert evaluation_split(args) == "val"
    args.gallery = "all"
    assert evaluation_split(args) is None
    (tmp_path / "all_val_ref_img_paths.json").touch()
    assert evaluation_split(args) == "val"
    args.task, args.gallery = "armbench3t1", "basket"
    assert evaluation_split(args) is None
    (tmp_path / "val_data_3t1.json").touch()
    assert evaluation_split(args) == "val"
    args.task = "defection1by1"
    assert evaluation_split(args) is None
    (tmp_path / "val_data.npy").touch()
    assert evaluation_split(args) == "val"
    args.validation_split = "test"
    assert evaluation_split(args) == "test"
    args.eval_freq = 0
    assert evaluation_split(args) is None
    args.eval = True
    assert evaluation_split(args) == "test"
