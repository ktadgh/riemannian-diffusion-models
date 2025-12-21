Implementation of the NeurIPS 2022 paper [Riemannian Diffusion Models](https://arxiv.org/abs/2208.07949).

So far, only the spherical experiments are implemented, and the KELBO still needs to be added.

## Creating the environment
The environment should be very easy to set up, the `requirements.txt` contains the version I use on my machine.

## Running the code
To train a network, the command is, 
```bash
python training.py --config config/configs/base_config.json
```
