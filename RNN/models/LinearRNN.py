import torch
import torch.nn as nn
class LinearRNN(nn.Module):
    def __init__(self, input_size, hidden_size, layers, num_classes, **kwargs):
        super().__init__()
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=layers,
            batch_first=True,
            nonlinearity='tanh',  # ignored
        )
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        B, T, D = x.shape
        h = torch.zeros(B, self.rnn.hidden_size, device=x.device)

        # only single layer RNN
        Wx = self.rnn.weight_ih_l0
        Wh = self.rnn.weight_hh_l0
        b = self.rnn.bias_ih_l0 + self.rnn.bias_hh_l0
        for t in range(T):
            h = x[:, t] @ Wx.T + h @ Wh.T + b

        return self.fc(h)