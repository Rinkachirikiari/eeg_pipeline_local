import torch
from braindecode.models import ShallowFBCSPNet, Deep4Net, EEGNetv4

def create_braindecode_model(model_type, n_channels, n_classes, input_window_samples, device='cuda', **kwargs):
    """
    Factory function to create BrainDecode models.

    Args:
        model_type (str): Type of the model ('shallow', 'deep4', 'eegnet').
        n_channels (int): Number of EEG channels.
        n_classes (int): Number of output classes.
        input_window_samples (int): Length of the input window in samples.
        device (str): Target device ('cuda' or 'cpu').
        kwargs: Additional arguments for the models.

    Returns:
        torch.nn.Module: Instantiated BrainDecode model moved to the specified device.
    """
    model_type = model_type.lower()
    
    if model_type == 'shallow':
        model = ShallowFBCSPNet(
            n_chans=n_channels,
            n_classes=n_classes,
            input_window_samples=input_window_samples,
            final_conv_length='auto',
            **kwargs
        )
    elif model_type == 'deep4':
        model = Deep4Net(
            n_chans=n_channels,
            n_classes=n_classes,
            input_window_samples=input_window_samples,
            final_conv_length='auto',
            **kwargs
        )
    elif model_type == 'eegnet':
        model = EEGNetv4(
            n_chans=n_channels,
            n_classes=n_classes,
            input_window_samples=input_window_samples,
            **kwargs
        )
    else:
        raise ValueError(f"Invalid model type '{model_type}'. Choose from 'shallow', 'deep4', or 'eegnet'.")

    # Move the model to the specified device
    return model.to(device)
