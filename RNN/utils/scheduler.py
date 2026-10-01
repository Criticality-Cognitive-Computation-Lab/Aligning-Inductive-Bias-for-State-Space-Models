import torch
import torch.optim as optim

def get_sheduler(optimizer, scheduler_type, **kwargs):
    """
    Returns a learning rate scheduler based on the specified type.

    Parameters:
    optimizer (torch.optim.Optimizer): The optimizer for which to schedule the learning rate.
    scheduler_type (str): The type of scheduler to create. Options are 'step', 'exponential', 'cosine'.
    **kwargs: Additional keyword arguments specific to the scheduler type.

    Returns:
    torch.optim.lr_scheduler._LRScheduler: The learning rate scheduler.
    """
    if scheduler_type == 'step':
        step_size = kwargs.get('step_size', 10)
        gamma = kwargs.get('gamma', 0.1)
        return optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    
    elif scheduler_type == 'exponential':
        gamma = kwargs.get('gamma', 0.95)
        return optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)
    
    elif scheduler_type == 'cosine':
        T_max = kwargs.get('epochs', 50)
        min_lr = kwargs.get('min_lr', 1e-6)
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max, eta_min=min_lr)
    
    elif scheduler_type == 'plateau':
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',  # 'min' for loss, 'max' for accuracy
            factor=kwargs.get('factor', 0.1),
            patience=kwargs.get('patience', 10),
            min_lr=kwargs.get('min_lr', 1e-6),
        )
    
    else:
        raise ValueError(f"Unsupported scheduler type: {scheduler_type}")