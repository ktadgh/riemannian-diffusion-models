## Creating the environment
The environment should be very easy to set up, the `requirements.txt` contains the version I use on my machine.

## Running the code
To train a network, the command is, for example, 
```bash
python training.py --root experiment1 --gamma 0.1 --k 1.0 --h 0.01
```
The training at the moment starts with all points at $x = 1.0, y = 0.0, z = 0.0$, changing that will require changing a few lines in the script. It also takes 500 denoising steps by default.
And then the reversal will load the latest checkpoint from the root directory by default:
```bash
python reversal.py --root experiment1 --gamma 0.1 --k 1.0 --h 0.01 --total_steps 500
```
and the denoised points will be saved to the root directory.


## Directory structure
```
├── data
│   ├── fire_qps.pth # saved tensor containing geographical fire data
│   └── maps.ipynb # making the globe maps from the overleaf
├── networks
│   └── networks.py  # score-matching network defined here
├── plotting
│   ├── plots.ipynb 
├── probability-flow-ode.py  ## WIP: for calculating 
├── reversal.py  # script for reversal after training
├── score-matching-3d.py  # script used to train on 3d data, ie. the derivative wrt the position, for the BVMF example in the overleaf
├── simulation_functions
│   ├── gbaoab_functions.py  # general gbaoab functions used for simulations 
│   ├── reversal_functions.py  # functions used only for the reversal
│   └── utils.py  # divergence function, may need to update to run on gpu
└── training.py  # script for training a score-matching network
```

7 directories, 19 files
