import os
from torch.utils.data import DataLoader
from torch.optim import Adam
import torch
import matplotlib
matplotlib.use("Agg")  # Non-GUI backend

# import matplotlib.pyplot as plt
from simulation_functions.network import ScoreNet
from simulation_functions.integrator import SDEIntegrator, ODEIntegrator
from simulation_functions.manifold import Manifold
from simulation_functions.sde import SDE
from config.parser import parse_config
from tqdm import trange, tqdm

# import matplotlib.pyplot as plt
import os
from tqdm import tqdm

# import matplotlib.pyplot as plt

# import torch
from datas.dataset import random_split
from utils.spherical_utils import plot_samples_on_sphere, create_video_and_plot

import aim

args = parse_config()  # loads the config and parameters


# Start an Aim run
run = aim.Run(experiment=args.experiment)

os.makedirs(args.root, exist_ok=True)
torch.set_default_dtype(torch.float32)
# creating the spherical manifold
manifold = Manifold([lambda x: (x[:, 0] ** 2 + x[:, 1] ** 2 + x[:, 2] ** 2) - 1])

sde = SDE(
    manifold, args.device)

sde_integrator = SDEIntegrator(manifold, sde)
ode_integrator = ODEIntegrator(manifold, sde)
score_model = (ScoreNet(manifold, sde, args.width).to(args.device)) #todo add device control :)


# shuffling the data
my_dataset = torch.load("./datas/fire_qps.pth").to(args.device)[...,:3]


idx = torch.randperm(my_dataset.size(0))
my_dataset = my_dataset[idx].float()

# Split sizes (customize these as needed)
total_size = my_dataset.size(0)
train_size = int(0.8 * total_size)
val_size = int(0.1 * total_size)
test_size = total_size - train_size - val_size

train_dataset, val_dataset, test_dataset = random_split(my_dataset, [0.8, 0.1, 0.1])


####### Main training loop #######
lr = 1e-5
n_epochs = 10000
tqdm_epoch = trange(n_epochs - args.resume_epoch)
optimizer = Adam(score_model.parameters(), lr=lr)

if args.resume_epoch != 0:
    optimizer.load_state_dict(
        torch.load(os.path.join(args.root, f"opt_ep{args.resume_epoch}.pth"))
    )
    score_model.load_state_dict(
        torch.load(os.path.join(args.root, f"model_ep{args.resume_epoch}.pth"))
    )



batch_size = 256
root_dir = args.root
i = 0
epoch_losses = []
corrs = []
epoch_no = 0

def force(x):
    return torch.zeros_like(x)

nlls = []
for epoch in tqdm_epoch:
    ##### Forward Noising Process ########################
    avg_loss = 0.0
    num_items = 0

    x_noised = sde_integrator.forward_integrator(train_dataset, steps = args.steps)

    random_t = torch.round(
        ((torch.rand((train_dataset.shape[0]*1,), dtype=torch.float32)).to(args.device))
        * (args.steps - 1)
    ).to(
        torch.int64
    )


    noised_samples = torch.gather(input=x_noised,dim=1,index=random_t.unsqueeze(-1).unsqueeze(-1).broadcast_to(x_noised.shape[0],1, 3)).squeeze(1)            

    if epoch == 0:
        create_video_and_plot(x_noised, noised_samples, random_t, run)

    del x_noised

    ########## Training #####################################################
    torch.manual_seed(epoch)
    data = torch.cat((noised_samples, (random_t.unsqueeze(-1) + 1) / (args.steps)), dim=-1)

    dataloader = DataLoader(data, batch_size=batch_size, shuffle=True, drop_last=True)
    t_dl = tqdm(dataloader)

    for pw in t_dl:
        sim_xpt = pw.to(args.device).detach()
        x = pw.to(args.device)
        i += 1
        loss_val = score_model.loss(sim_xpt)

        t_dl.set_description(f"Loss = {loss_val.item()}")
        loss_val.backward()
        torch.nn.utils.clip_grad_norm_(score_model.parameters(), max_norm=0.10)
        num_items += 1

        optimizer.step()
        optimizer.zero_grad()

        avg_loss += loss_val.detach().item()

    run.track(avg_loss / num_items, name="average_loss", step=epoch)


    if epoch % args.validate_freq == 0:
        x = sde.sample_uniform(100)
        x_rev, prob = ode_integrator.reverse_integrator(score_model, x)
        run.track(prob.mean(), name="log_prob", step=epoch)
        plot_samples_on_sphere(x_rev, epoch, run, label ="reverse ODE samples")