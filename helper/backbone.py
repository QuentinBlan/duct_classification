def freeze_backbone_params(m, model_type: str):
    """Freeze backbone layers, leaving classifier trainable."""
    if model_type == 'convnext':
        for p in m.features.parameters():
            p.requires_grad = False
    elif model_type == 'shufflenet':
        for name, p in m.named_parameters():
            if not name.startswith('fc.'):
                p.requires_grad = False
    elif model_type == 'efficientnet':
        for p in m.features.parameters():
            p.requires_grad = False


def set_backbone_trainable(m, model_type: str, trainable: bool):
    """Toggle backbone trainability (used to unfreeze in phase 2)."""
    if model_type == 'convnext':
        for p in m.features.parameters():
            p.requires_grad = trainable
    elif model_type == 'shufflenet':
        for name, p in m.named_parameters():
            if not name.startswith('fc.'):
                p.requires_grad = trainable
    elif model_type == 'efficientnet':
        for p in m.features.parameters():
            p.requires_grad = trainable
