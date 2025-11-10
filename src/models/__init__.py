from .yolo import YOLOX
from .pafpn import YOLOPAFPN
from .yolo_head import YOLOHeads
from src.utils.config_loader import get_model_config


def create_yolox_model(model_name: str, num_classes: int, pretrained: bool = False):
    cfg_root = get_model_config().get("MODELS", {})
    if model_name not in cfg_root:
        raise ValueError(
            f"Model '{model_name}' not found in model_config.yaml. "
            f"Available models: {list(cfg_root.keys())}"
        )

    cfg = cfg_root[model_name].copy()
    if num_classes is not None:
        cfg["num_classes"] = num_classes

    depth = cfg["depth"]
    width = cfg["width"]
    act = cfg.get("act", "SiLu")
    depthwise = cfg.get("depthwise", False)
    in_features = tuple(cfg.get("in_features", ("dark3", "dark4", "dark5")))

    # YOLOPAFPN 内部已经包含 CSPDarknet，因此直接作为 backbone 使用
    backbone = YOLOPAFPN(
        width=width,
        depth=depth,
        in_features=in_features,
        depthwise=depthwise,
        act=act,
    )

    # 获取 YOLOPAFPN 的输出通道数
    in_channels = backbone.out_channels

    head = YOLOHeads(
        num_classes=cfg["num_classes"],
        width=width,
        in_channels=in_channels,  # 确保与 YOLOPAFPN 的输出通道数匹配
        act=act,
    )

    model = YOLOX(backbone=backbone, neck=None, head=head)
    model.train()
    return model