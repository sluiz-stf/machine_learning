import numpy as np
from sklearn.preprocessing import StandardScaler


def sequences(x, train, test, window=12):
    scaler = StandardScaler().fit(x[train])
    scaled = scaler.transform(x).astype("float32")

    def windows(indices):
        return scaled[indices[:, None] - np.arange(window - 1, -1, -1)]

    return windows(train[window - 1 :]), windows(test), scaler


def lstm(x, y, train, test, seed):
    import sys

    import torch
    from torch import nn

    # Use native CPU recurrent kernels on Windows.
    if sys.platform == "win32":
        torch.backends.mkldnn.enabled = False
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    a, b, _ = sequences(x, train, test)
    target = y.high_change.to_numpy()[train][-len(a) :]
    mean, sd = target.mean(), max(target.std(), 1e-8)
    observed = torch.tensor((target - mean) / sd, dtype=torch.float32)
    inputs = torch.from_numpy(a)
    encoder = nn.LSTM(a.shape[-1], 16, batch_first=True)
    readout = nn.Linear(16, 1)
    optimizer = torch.optim.Adam(
        [*encoder.parameters(), *readout.parameters()], lr=0.005
    )

    def predict(batch):
        states, _ = encoder(batch)
        return readout(states[:, -1]).flatten()

    for _ in range(6):
        for start in range(0, len(inputs), 64):
            optimizer.zero_grad()
            pred = predict(inputs[start : start + 64])
            loss = nn.functional.mse_loss(pred, observed[start : start + 64])
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        change = predict(torch.from_numpy(b)).numpy() * sd + mean
    return y.close.to_numpy()[test] * (1 + change)
