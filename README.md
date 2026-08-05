# Imagining Trajectories for Anomaly Detection in Reinforcement Learning from Images (ITRM)



### Installation

- Recommended python version: 3.10
- Recommended OS: Ubuntu 24.04
- Recommended Hardware: Nvidia-GPU with at least 24GB of GPU-Memory, e.g.  RTX 3090 or later

we recommend using uv(https://docs.astral.sh/uv/). If you don't have it, install it with: 

    $ curl -LsSf https://astral.sh/uv/install.sh | sh



## Usage

#### Get the data


download the Anomaly-Gym datasets [here](https://owncloud.fraunhofer.de/index.php/s/2w5gQkbVfYa8MmQ), e.g. via command line:

    curl -L -J -O "https://owncloud.fraunhofer.de/index.php/s/2w5gQkbVfYa8MmQ/download"
    
unzip the datasets:
    
    tar -xvf anomaly_gym_datasets.tar.gz -C data/

after unzipping, the data folder should look like this:

```
data
└── anomaly_gym_datasets
    └── TQC-onset_random-seed_10000
        ├── CAR-LaneKeep
        └── ....
```

# Training and evaluating detectors

 For simplicity, we train and evaluate in one single script(`src/anomrl/exp/eval/train_eval_detector.py`):

```bash
uv run train_eval data.env_id=SAP-Goal0 detector=itrm 
```


- see `src/anomrl/exp/eval/train_eval_detector.py` for more details

- see `src/anomrl/exp/eval/cfgs` for all available options and configurations.
