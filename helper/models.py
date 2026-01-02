import torch.nn as nn
import torchvision.models as models


def create_model(model_type: str, weights_choice: str, num_classes: int):
    """Factory for backbone selection and classifier replacement.
    Returns (model, model_name_str, weights_enum)
    """
    if model_type == 'convnext':
        weights_enum = None
        if weights_choice == 'DEFAULT':
            weights_enum = models.ConvNeXt_Tiny_Weights.DEFAULT
        elif weights_choice == 'IMAGENET1K_V1':
            weights_enum = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        model = models.convnext_tiny(weights=weights_enum)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
        model_name = "ConvNeXt-Tiny"

    elif model_type == 'shufflenet':
        weights_enum = None
        if weights_choice == 'DEFAULT':
            weights_enum = models.ShuffleNet_V2_X1_0_Weights.DEFAULT
        elif weights_choice == 'IMAGENET1K_V1':
            weights_enum = models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1
        model = models.shufflenet_v2_x1_0(weights=weights_enum)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        model_name = "ShuffleNet-V2-x1.0"

    elif model_type == 'efficientnet':
        weights_enum = None
        if weights_choice == 'DEFAULT':
            weights_enum = models.EfficientNet_B0_Weights.DEFAULT
        elif weights_choice == 'IMAGENET1K_V1':
            weights_enum = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        model = models.efficientnet_b0(weights=weights_enum)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        model_name = "EfficientNet-B0"

    else:
        raise ValueError(f"Unknown model_type: {model_type}. Choose 'convnext' or 'shufflenet'.")

    return model, model_name, weights_enum
