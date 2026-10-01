import torch.nn as nn


class StandardRNN(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        layers,
        num_classes,
        nonlinearity='tanh',
        bias=False,
        **kwargs,
    ):
        super().__init__()
        rnn_nonlinearity = nonlinearity if nonlinearity in {'tanh', 'relu'} else 'tanh'

        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=layers,
            nonlinearity=rnn_nonlinearity,
            bias=bias,
            batch_first=True,
        )
        self.readout = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, num_classes),
        )

    def forward(self, x):
        _, h_n = self.rnn(x)
        return self.readout(h_n[-1])
