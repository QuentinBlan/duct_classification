from torchvision import transforms


def build_transforms(hp, mean_std):
    """Construct training and validation transforms based on HP settings.
    Returns (transform_train, transform_val)
    """
    if not hp['use_augmentation']:
        t_val = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            #transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(*mean_std),
        ])
        t_train = t_val
        print("Using ORIGINAL dataset: no augmentation")
    else:
        t_val = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            #transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(*mean_std),
        ])

        t_list = [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            #transforms.Grayscale(num_output_channels=3),
        ]

        #not needed if applied in the simulation
        """ # Rotation
        if hp['rotation_degrees'] > 0:
            t_list.append(transforms.RandomRotation(hp['rotation_degrees'])) """

        # Color jitter
        if any(v > 0 for v in [hp['brightness'], hp['contrast'], hp['saturation']]):
            t_list.append(transforms.ColorJitter(
                brightness=hp['brightness'],
                contrast=hp['contrast'],
                saturation=hp['saturation']
            ))

        #too aggressive
        """ # Perspective
        if hp['perspective_distortion'] > 0:
            t_list.append(
                transforms.RandomPerspective(
                    distortion_scale=hp['perspective_distortion'],
                    p=1.0
                )
            ) """

        # Blur
        if hp['blur_kernel_size'] > 1:
            t_list.append(
                transforms.GaussianBlur(
                    kernel_size=hp['blur_kernel_size'],
                    sigma=hp['blur_sigma']
                )
            )

        t_list += [
            transforms.ToTensor(),
            transforms.Normalize(*mean_std),
        ]

        t_train = transforms.Compose(t_list)

        print("Using AUGMENTED dataset for training")
    return t_train, t_val
