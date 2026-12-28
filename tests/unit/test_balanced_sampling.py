import pytest

from football_vision.training.balanced_sampling import build_parent_plan, create_sampler


def record(iid,parent,group="partial",source="match-a"):
    return {"image_id":iid,"parent_key":parent,"group":group,"source":source}


def test_parent_views_do_not_increase_sampling_mass():
    original=[record(1,"a"),record(2,"b"),record(3,"c","background")]
    cropped=original+[record(4,"a")]
    old=build_parent_plan(original)
    new=build_parent_plan(cropped)
    assert [(p["key"],p["weight"]) for p in old] == [(p["key"],p["weight"]) for p in new]
    assert sum(p["weight"] for p in new) == pytest.approx(1)


def test_group_mass_and_source_balance_do_not_depend_on_frame_count():
    data=[record(i,f"a-{i}") for i in range(10)]+[record(20,"b",source="match-b"),record(21,"n","background")]
    plan=build_parent_plan(data,{"partial":.8,"background":.2})
    assert sum(p["weight"] for p in plan if p["source"]=="match-b") == pytest.approx(.4)
    assert sum(p["weight"] for p in plan if p["group"]=="background") == pytest.approx(.2)


def test_pair_has_identical_parent_draws_with_or_without_crop_views():
    pytest.importorskip("torch")
    a=[record(1,"a"),record(2,"b")]
    b=a+[record(3,"a"),record(4,"b")]
    draw_a=list(create_sampler(build_parent_plan(a),[1,2],num_samples=100,seed=42))
    draw_b=list(create_sampler(build_parent_plan(b),[1,2,3,4],num_samples=100,seed=42))
    parent_a=[a[index]["parent_key"] for index in draw_a]
    parent_b=[b[index]["parent_key"] for index in draw_b]
    assert parent_a==parent_b
    assert set(draw_b)=={0,1,2,3}


@pytest.mark.parametrize("data",[[],[record(1,"a"),record(1,"b")],
                                [record(1,"a"),record(2,"a","background")]])
def test_invalid_parent_plan_fails_closed(data):
    with pytest.raises(ValueError):
        build_parent_plan(data)


def test_sampler_rejects_missing_dataset_ids():
    pytest.importorskip("torch")
    with pytest.raises(ValueError,match="exactly"):
        create_sampler(build_parent_plan([record(1,"a")]),[1,2],num_samples=8,seed=42)


def test_loader_override_is_train_only_scoped_and_accumulation_aligned(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    torch=pytest.importorskip("torch")
    pytest.importorskip("rfdetr")
    from rfdetr.training.module_data import RFDETRDataModule
    from torch.utils.data import DataLoader, TensorDataset

    from football_vision.training.balanced_sampling import balanced_training
    from football_vision.training.integrity import sha256_file

    dataset=TensorDataset(torch.arange(4))
    dataset.ids=[1,2,3,4]
    base=lambda self: DataLoader(dataset,batch_size=1)
    monkeypatch.setattr(RFDETRDataModule,"train_dataloader",base)
    original_val=RFDETRDataModule.val_dataloader
    folder=tmp_path/"train"
    folder.mkdir()
    annotations=folder/"_annotations.coco.json"
    annotations.write_text("{}",encoding="utf-8")
    plan=tmp_path/"sampling.json"
    plan.write_text(json.dumps({"annotations_sha256":sha256_file(annotations),
        "group_masses":{"partial":1},"records":[record(i,str(i)) for i in dataset.ids]}),encoding="utf-8")
    config={"seed":42,"balanced_sampling":{"plan_path":str(plan),"plan_sha256":sha256_file(plan),"samples_per_epoch":8}}
    module=SimpleNamespace(trainer=SimpleNamespace(world_size=1,current_epoch=0),
                           train_config=SimpleNamespace(grad_accum_steps=4))
    with balanced_training(config,project_root=tmp_path,dataset_dir=tmp_path):
        loader=RFDETRDataModule.train_dataloader(module)
        first=[int(batch[0].item()) for batch in loader]
        assert len(first)==8
        module.trainer.current_epoch=1
        second=[int(batch[0].item()) for batch in loader]
        assert second != first
        assert [int(batch[0].item()) for batch in loader] == second
        assert RFDETRDataModule.val_dataloader is original_val
    assert RFDETRDataModule.train_dataloader is base
    assert RFDETRDataModule.val_dataloader is original_val


def test_epoch_changes_parent_draws_but_preserves_paired_trial_parent_alignment():
    pytest.importorskip("torch")
    epoch={"value":0}
    a=[record(i,str(i)) for i in range(20)]
    b=a+[record(20+i,str(i)) for i in range(20)]
    sampler_a=create_sampler(build_parent_plan(a),list(range(20)),num_samples=100,seed=42,epoch_getter=lambda:epoch["value"])
    sampler_b=create_sampler(build_parent_plan(b),list(range(40)),num_samples=100,seed=42,epoch_getter=lambda:epoch["value"])
    first=list(sampler_a)
    assert first == list(sampler_a)
    epoch["value"]=1
    second=list(sampler_a)
    assert second != first
    assert [a[i]["parent_key"] for i in second] == [b[i]["parent_key"] for i in sampler_b]


def test_invalid_dynamic_epoch_fails_closed():
    pytest.importorskip("torch")
    sampler=create_sampler(build_parent_plan([record(1,"a")]),[1],num_samples=8,seed=42,epoch_getter=lambda:-1)
    with pytest.raises(ValueError,match="epoch"):
        list(sampler)
