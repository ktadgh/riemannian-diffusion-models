import torch
from torch.utils.data import Dataset, Subset


def random_split(dataset, lengths, seed=0):
    if lengths is None:
        return dataset, dataset, dataset
    elif sum(lengths) == len(dataset):
        pass
    elif sum(lengths) == 1:  # lengths as fractions
        lengths = [int(l * len(dataset)) for l in lengths]
        lengths[-1] = len(dataset) - sum(lengths[:-1])
    else:
        raise ValueError(
            "Sum of input lengths does not equal the length of the input dataset"
        )

    generator = torch.Generator().manual_seed(seed)  # use the seed

    indices = torch.randperm(len(dataset), generator=generator)
    return [
        dataset[indices[sum(lengths[:i]) : sum(lengths[: i + 1])]]
        for i in range(len(lengths))
    ]
