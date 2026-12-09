import torch
from torch import nn
from torch.nn.functional import relu, mse_loss
import numpy as np
import matplotlib.pyplot as plt

MODELS = r'models'
NAME = r'compass_rnn_1.pth'
DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'

# global simulation/model parameters:
dt = 0.05
T = 8 # seconds
N_T = np.ceil(T / dt).astype(int) # time coarseness
batch_size = 64
N_prime = 10

def simulate_fly(
    batch_size=batch_size, 
    N_t=N_T,
    *,
    velocity_std=1.5, 
    velocity_rho=0.95, 
    N_prime=N_prime, 
    N_pause=20, 
    p_pause=0.3,
    device=DEVICE,
):
    """
        Independent simulation runs of the fly for the purpose of training
        the RNN.
        The fly is initially primed as stationary, then moves on a random,
        changing trajectory. It occasionally pauses its steering.
        Angles and velocities are in radians.

        Returns [inputs and targets] for training, and additionally the
        [heading] is returned (for plotting).
    """
    theta0 = 2 * torch.pi * torch.rand(batch_size, device=device) - torch.pi
    
    # Correlated velocities, with stationary standard deviation velocity_std.
    omega = torch.empty(batch_size, N_t, device=device)
    v = velocity_std * torch.randn(batch_size, device=device)
    innovations = torch.randn(batch_size, N_t, device=device)
    innovation_std = velocity_std * np.sqrt(1 - velocity_rho**2)
    for t in range(N_t):
        v = velocity_rho * v + innovation_std * innovations[:, t]
        omega[:, t] = v

    blocks = np.ceil(N_t / N_pause).astype(int)
    moving = torch.rand(batch_size, blocks, device=device) >= p_pause
    omega *= moving.repeat_interleave(N_pause, dim=1)[:, :N_t]
    omega[:, :N_prime] = 0.0

    theta = theta0[:, None] + dt * omega.cumsum(dim=1)
    targets = torch.stack((theta.cos(), theta.sin()), dim=-1)

    inputs = torch.zeros(batch_size, N_t, 3, device=device)
    inputs[:, :, 0] = omega
    inputs[:, :N_prime, 1] = theta0.cos()[:, None]
    inputs[:, :N_prime, 2] = theta0.sin()[:, None]
    return inputs, targets, theta

class CompassRNN(nn.Module):
    """
        h_next = (1 - alpha)*h + alpha*ReLU(W_rec*h + W_in*u + b)
        Similar to Cueva et al. 2020: https://arxiv.org/pdf/1912.10189
    """
    def __init__(self, hidden_size=64, tau=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.dt = dt
        self.tau = tau
        self.alpha = dt / tau

        self.input = nn.Linear(3, hidden_size, bias=False)
        self.recurrent = nn.Linear(hidden_size, hidden_size, bias=True)
        self.readout = nn.Linear(hidden_size, 2)

        # Random connectivity
        nn.init.orthogonal_(self.recurrent.weight, gain=1.2)
        nn.init.constant_(self.recurrent.bias, 0.05)
        nn.init.normal_(self.input.weight, std=0.3)
        nn.init.zeros_(self.readout.bias)

    def step(self, h, u):
        drive = self.recurrent(h) + self.input(u)
        return (1 - self.alpha) * h + self.alpha * relu(drive)

    def forward(self, inputs, h0=None):
        """
        Return predictions (B,T,2) and all hidden states (B,T,H).
        Supply h0 to access a perturbed state.
        """
        h = inputs.new_zeros(inputs.shape[0], self.hidden_size) if h0 is None else h0
        states = []
        for u in inputs.unbind(dim=1):
            h = self.step(h, u)
            states.append(h)
        states = torch.stack(states, dim=1)
        return self.readout(states), states

def train(model, updates=2000, batch_size=batch_size):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []

    # Training loop gradually increases trial lengths
    for update in range(1, updates + 1):
        fraction = min(1.0, update / 500)
        N_trial = max(N_prime + 1, int(N_T * (0.4 + 0.6 * fraction)))

        inputs, targets, _ = simulate_fly(
            batch_size, N_trial
        )
        predicted, _ = model(inputs)

        # We are not interested in the rnn performance during priming.
        loss = mse_loss(predicted[:, N_prime:], targets[:, N_prime:])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(loss.item())

        if update == 1 or update % 250 == 0:
            print(f"Update {update:4d}/{updates}: MSE={loss.item():.5f}", flush=True)
    return losses

@torch.no_grad()
def evaluate(model, batch_size=256):
    """Evaluate new random trials using circular angular error."""
    model.eval()
    inputs, targets, theta = simulate_fly(
        batch_size, N_T
    )
    predicted, states = model(inputs)
    heading = torch.atan2(predicted[..., 1], predicted[..., 0])
    difference = heading - theta
    error = torch.atan2(difference.sin(), difference.cos())
    mae_deg = error[:, N_prime:].abs().mean().item() * 180 / torch.pi
    mse = mse_loss(predicted[:, N_prime:], targets[:, N_prime:]).item()
    return {
        "mae_deg": mae_deg,
        "mse": mse,
        "inputs": inputs.cpu(),
        "targets": targets.cpu(),
        "predicted": predicted.cpu(),
        "states": states.cpu(),
        "theta": theta.cpu(),
    }

def heading_plot(result):
    inputs = result["inputs"][0].numpy()
    targets = result["targets"][0].numpy()
    predicted = result["predicted"][0].numpy()
    time = (torch.arange(len(inputs)) + 1).numpy() * dt
    fig, axes = plt.subplots(3, 1, figsize=(9, 6), sharex=True)
    axes[0].plot(time, inputs[:, 0], color="0.25")
    axes[0].set_ylabel("Velocity\n(rad/s)")
    for i, label in enumerate(("cos(heading)", "sin(heading)")):
        axes[i + 1].plot(time, targets[:, i], label="Target", color="0.25")
        axes[i + 1].plot(time, predicted[:, i], "--", label="RNN", color="tab:red")
        axes[i + 1].set_ylabel(label)
        axes[i + 1].set_ylim(-1.3, 1.3)
    for ax in axes:
        ax.axvspan(0, N_prime * dt, color="black", alpha=0.12)
        ax.grid(alpha=0.2)
    axes[1].legend(loc="upper right")
    axes[-1].set_xlabel("time")
    fig.suptitle("RNN heading prediction on a new trial")
    fig.tight_layout()

    try:
        fig.savefig('figures/rnn_fly.png')
    except: pass

def compass_plot(model):
    fig, axes = plt.subplots(1, 2, figsize=(9, 6), sharex=True)

    weights = model.recurrent.weight.detach().cpu().numpy() # connection from neuron j to neuron i
    W_plot = axes[0].imshow(weights, cmap='RdYlBu')
    rng = np.random.default_rng()
    random_noise = rng.uniform(-1, 1, (64, 64))
    random_graph = -np.sort(-np.abs(random_noise), axis=0)
    random_graph = (random_graph - np.min(random_graph, axis=0)) / np.ptp(random_graph, axis=0)
    connectivities = -np.sort(-np.abs(weights), axis=0) 
    connectivities = (connectivities - np.min(connectivities, axis=0)) / np.ptp(connectivities, axis=0)
    axes[1].plot(connectivities, 'k-', alpha=0.1, label='rnn weights')
    axes[1].plot(np.mean(connectivities, axis=1), 'k--', linewidth=3)
    axes[1].plot(random_graph, 'r-', alpha=0.1, label='random graph')
    axes[1].plot(np.mean(random_graph, axis=1), 'r--', linewidth=3)


    axes[1].set_box_aspect(1)
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    axes[1].legend(by_label.values(), by_label.keys())
    #axes[1].legend()
    #axes[2].set_box_aspect(1)

    axes[0].set_xlabel('node\n(arbitrary order)')
    #axes[0].set_xticks([])
    axes[1].set_xlabel('node\n(sorted by activation strength)')
    axes[1].set_ylabel('connectivity (normalized)')

    fig.colorbar(W_plot, location='left', fraction=0.05)
    fig.suptitle('RNN Connectivity')
    fig.tight_layout()

    try:
        fig.savefig('figures/rnn_weights.png')
    except: pass

def pca_plot(model):
    fig, axes = plt.subplots(1, 2, figsize=(9, 6), sharex=True)
    
    weights = model.recurrent.weight.detach().cpu().numpy() # connection from neuron j to neuron i

    U, S, Vh = np.linalg.svd(weights, full_matrices=True)
    U2, S2, V2 = np.linalg.svd(weights.T, full_matrices=True)
    axes[0].plot((weights @ Vh.T.conj())[:, :2], 'k.')
    axes[1].plot(U2 @ np.diag(S2)[:, :2], 'k.')

    try:
        fig.savefig('figures/rnn_neuron_pca.png')
    except: pass


def plot_all(result, model):
    heading_plot(result)
    compass_plot(model)
    pca_plot(model)

def main(model_path=None):
    model_path = f'{MODELS}/{NAME}' if not model_path else model_path
    model = CompassRNN().to(DEVICE)
    try:
        model.load_state_dict(torch.load(model_path, weights_only=True))
    except Exception as _:
        torch.manual_seed(1996)
        
        train(model, 2000)
        torch.save(model.state_dict(), model_path)

    torch.manual_seed(2026)
    result = evaluate(model)
    print(f"Held-out MSE: {result['mse']:.5f}")
    print(f"Held-out mean absolute angular error: {result['mae_deg']:.2f} degrees")

    plot_all(result, model)

if __name__ == "__main__":
    main()