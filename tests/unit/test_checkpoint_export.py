import pytest
import torch

from football_vision.training.checkpoint_export import export_epoch_weights
from football_vision.training.integrity import sha256_file


def files(tmp_path):
    template,source,out=[tmp_path/name for name in ("template.pth","epoch.ckpt","out.pth")]
    torch.save({"args":{"class_names":["ball"]},"model_name":"RFDETRSmall",
                "model":{"weight":torch.zeros(2)}},template)
    torch.save({"epoch":2,"state_dict":{"model.weight":torch.ones(2)},
                "optimizer_states":[{"do_not_export":True}]},source)
    return source,template,out


def test_epoch_weights_and_only_bound_metadata_are_exported(tmp_path):
    source,template,out=files(tmp_path)
    result=export_epoch_weights(source,template,out,expected_template_sha256=sha256_file(template))
    saved=torch.load(out,weights_only=True)
    assert torch.equal(saved["model"]["weight"],torch.ones(2))
    assert saved["args"]=={"class_names":["ball"]}
    assert saved["epoch"]==2
    assert "optimizer_states" not in saved
    assert result["sha256"]==sha256_file(out)
    with pytest.raises(FileExistsError):
        export_epoch_weights(source,template,out,expected_template_sha256=sha256_file(template))


@pytest.mark.parametrize("bad",[{"model.other":torch.ones(2)},
    {"model.weight":torch.ones(3)},{"model.weight":torch.tensor([float("nan"),0])}])
def test_shape_names_and_finite_values_fail_closed(tmp_path,bad):
    source,template,out=files(tmp_path)
    torch.save({"state_dict":bad},source)
    with pytest.raises(ValueError):
        export_epoch_weights(source,template,out,expected_template_sha256=sha256_file(template))
    assert not out.exists()


def test_changed_template_fails_closed(tmp_path):
    source,template,out=files(tmp_path)
    with pytest.raises(ValueError,match="checksum"):
        export_epoch_weights(source,template,out,expected_template_sha256="0"*64)
    assert not out.exists()
