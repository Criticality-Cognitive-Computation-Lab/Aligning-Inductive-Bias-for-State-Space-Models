from models import LinearRNN, Reservoir, ESN, StandardRNN

def get_model(model_name: str, **kwargs):
    '''
    Model selector.
    Args:
        model_name (str): Name of the model architecture.
        kwargs: Additional arguments for the specific model.
    Returns:
        model: An instance of the specified model.
    '''
    MODELS = {
        'linearrnn': LinearRNN,
        'standardrnn': StandardRNN,
        'standard rnn': StandardRNN,
        'starndard rnn': StandardRNN,
        'reservoir': Reservoir,
        'esn': ESN,
        # Add other models as needed
    }
    model_name = model_name.lower().strip()
    if model_name not in MODELS:
        raise ValueError(f"Unsupported model: {model_name}")
    
    return MODELS[model_name](**kwargs)
